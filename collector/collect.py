"""Binance BTCUSDT spot + USD-M perp collector (bookTicker + aggTrade) -> Parquet.

Run:  python collector/collect.py --out data
Stop: Ctrl-C (flushes buffers).

Design notes
- Three connections, because USD-M futures routes by data type since 2026-03-06:
    spot   wss://stream.binance.com:9443/stream?streams=btcusdt@bookTicker/btcusdt@aggTrade
    um pub wss://fstream.binance.com/public/stream?streams=btcusdt@bookTicker
    um mkt wss://fstream.binance.com/market/stream?streams=btcusdt@aggTrade
  Mixing categories on one futures connection silently drops one of them.
- ts_local (us, UTC) is stamped immediately on receipt, before JSON parsing.
- Spot bookTicker has NO exchange timestamp -> ts_exchange is null there.
- Records buffer in memory and flush to a new Parquet part file every
  FLUSH_SECS, partitioned venue/stream/date/hour. A crash loses <= FLUSH_SECS.
- Watchdog reconnects a connection if any of its streams is silent for STALL_SECS.
  Binance drops connections every 24h; we reconnect proactively before that too.
- Every connect/disconnect/stall is appended to events.jsonl so gaps are
  quantifiable later (a gap = disconnect ts -> next connect ts).
"""
import argparse
import asyncio
import json
import logging
import os
import signal
import time
from collections import defaultdict
from datetime import datetime, timezone

import pyarrow as pa
import pyarrow.parquet as pq
import websockets

SYMBOL = "btcusdt"
FLUSH_SECS = 60
STALL_SECS = 20          # BTCUSDT bookTicker updates many times/sec; 20s silence = dead
MAX_CONN_SECS = 23 * 3600  # reconnect before Binance's 24h cutoff
STATS_SECS = 60

CONNECTIONS = {
    "spot": {
        "venue": "binance_spot",
        "url": f"wss://stream.binance.com:9443/stream?streams={SYMBOL}@bookTicker/{SYMBOL}@aggTrade",
        "streams": ["bookTicker", "aggTrade"],
    },
    "um_public": {
        "venue": "binance_um",
        "url": f"wss://fstream.binance.com/public/stream?streams={SYMBOL}@bookTicker",
        "streams": ["bookTicker"],
    },
    "um_market": {
        "venue": "binance_um",
        "url": f"wss://fstream.binance.com/market/stream?streams={SYMBOL}@aggTrade",
        "streams": ["aggTrade"],
    },
}

SCHEMAS = {
    "bookTicker": pa.schema([
        ("ts_exchange", pa.int64()), ("ts_local", pa.int64()),
        ("symbol", pa.string()), ("venue", pa.string()),
        ("update_id", pa.int64()),
        ("bid_px", pa.float64()), ("bid_qty", pa.float64()),
        ("ask_px", pa.float64()), ("ask_qty", pa.float64()),
    ]),
    "aggTrade": pa.schema([
        ("ts_exchange", pa.int64()), ("ts_local", pa.int64()),
        ("symbol", pa.string()), ("venue", pa.string()),
        ("agg_id", pa.int64()),
        ("price", pa.float64()), ("qty", pa.float64()),
        ("is_buyer_maker", pa.bool_()),
    ]),
}

log = logging.getLogger("collector")


class Sink:
    """Buffers rows per (venue, stream); flushes to part files."""

    def __init__(self, out_dir):
        self.out = out_dir
        self.buf = defaultdict(list)
        self.counts = defaultdict(int)        # lifetime counts per (venue, stream)
        self.last_seen = {}                    # (conn, stream) -> monotonic time
        self.part = 0
        os.makedirs(out_dir, exist_ok=True)
        self.events_path = os.path.join(out_dir, "events.jsonl")

    def add(self, venue, stream, row):
        self.buf[(venue, stream)].append(row)
        self.counts[(venue, stream)] += 1

    def event(self, **kw):
        kw["ts_local"] = time.time_ns() // 1000
        with open(self.events_path, "a") as f:
            f.write(json.dumps(kw) + "\n")

    def flush(self):
        buf, self.buf = self.buf, defaultdict(list)
        self.part += 1
        for (venue, stream), rows in buf.items():
            if not rows:
                continue
            # partition by the local receive time of the first row in the batch
            dt = datetime.fromtimestamp(rows[0]["ts_local"] / 1e6, tz=timezone.utc)
            d = os.path.join(self.out, f"venue={venue}", f"stream={stream}",
                             f"date={dt:%Y-%m-%d}", f"hour={dt:%H}")
            os.makedirs(d, exist_ok=True)
            table = pa.Table.from_pylist(rows, schema=SCHEMAS[stream])
            fname = f"part-{int(time.time())}-{self.part}.parquet"
            tmp = os.path.join(d, "." + fname + ".tmp")
            pq.write_table(table, tmp, compression="zstd")
            os.replace(tmp, os.path.join(d, fname))  # atomic: no half-written files


def parse(venue, stream, ts_local, d):
    """d is the inner 'data' dict. ts_local is stamped by the caller before parsing."""
    if stream == "bookTicker":
        return {
            "ts_exchange": (d.get("E") or None) and d["E"] * 1000,  # futures: ms -> us; spot: absent
            "ts_local": ts_local, "symbol": d["s"], "venue": venue,
            "update_id": d["u"],
            "bid_px": float(d["b"]), "bid_qty": float(d["B"]),
            "ask_px": float(d["a"]), "ask_qty": float(d["A"]),
        }
    return {
        "ts_exchange": d["E"] * 1000,
        "ts_local": ts_local, "symbol": d["s"], "venue": venue,
        "agg_id": d["a"], "price": float(d["p"]), "qty": float(d["q"]),
        "is_buyer_maker": bool(d["m"]),
    }


async def run_connection(name, cfg, sink, stop):
    venue, url = cfg["venue"], cfg["url"]
    backoff = 1
    while not stop.is_set():
        started = time.monotonic()
        try:
            # websockets answers server pings automatically; our own ping adds liveness detection
            async with websockets.connect(url, ping_interval=20, ping_timeout=20,
                                          max_queue=None, close_timeout=5) as ws:
                log.info("%s connected", name)
                sink.event(type="connect", conn=name, venue=venue)
                for s in cfg["streams"]:
                    sink.last_seen[(name, s)] = time.monotonic()
                backoff = 1
                while not stop.is_set():
                    if time.monotonic() - started > MAX_CONN_SECS:
                        raise RuntimeError("scheduled reconnect")
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=STALL_SECS)
                    except asyncio.TimeoutError:
                        raise RuntimeError(f"stall: no message for {STALL_SECS}s")
                    ts_local = time.time_ns() // 1000   # stamp BEFORE parsing
                    try:
                        m = json.loads(msg)
                        stream = m["stream"].split("@", 1)[1]
                        row = parse(venue, stream, ts_local, m["data"])
                    except Exception:
                        sink.counts[(venue, "parse_errors")] += 1
                        log.exception("%s parse error: %.200s", name, msg)
                        continue
                    sink.add(venue, stream, row)
                    sink.last_seen[(name, stream)] = time.monotonic()
                    # per-stream silence (another stream on the same socket keeps it alive)
                    for s in cfg["streams"]:
                        if time.monotonic() - sink.last_seen[(name, s)] > STALL_SECS:
                            raise RuntimeError(f"stream {s} silent for {STALL_SECS}s")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("%s disconnected: %r (retry in %ss)", name, e, backoff)
            sink.event(type="disconnect", conn=name, venue=venue, reason=repr(e))
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30)
    sink.event(type="stopped", conn=name)


async def periodic(sink, stop):
    last = {}
    t = 0
    while not stop.is_set():
        await asyncio.sleep(1)
        t += 1
        if t % FLUSH_SECS == 0:
            await asyncio.get_running_loop().run_in_executor(None, sink.flush)
        if t % STATS_SECS == 0:
            parts = []
            for k, v in sorted(sink.counts.items()):
                parts.append(f"{k[0]}/{k[1]}={v} (+{(v - last.get(k, 0)) / STATS_SECS:.1f}/s)")
                last[k] = v
            log.info("counts: %s", "  ".join(parts))
            # loud assertion: a stream that has never delivered anything
            for cname, cfg in CONNECTIONS.items():
                for s in cfg["streams"]:
                    if sink.counts[(cfg["venue"], s)] == 0 and t >= 2 * STATS_SECS:
                        log.error("ALERT: %s/%s has delivered NOTHING (routing?)", cfg["venue"], s)


async def main(out_dir):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sink = Sink(out_dir)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
    except NotImplementedError:
        pass  # Windows: Ctrl-C is handled by the finally block below
    sink.event(type="start")
    tasks = [asyncio.create_task(run_connection(n, c, sink, stop)) for n, c in CONNECTIONS.items()]
    tasks.append(asyncio.create_task(periodic(sink, stop)))
    try:
        await stop.wait()
    finally:
        log.info("stopping, flushing...")
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        sink.flush()
        sink.event(type="shutdown")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    try:
        asyncio.run(main(args.out))
    except KeyboardInterrupt:
        pass
