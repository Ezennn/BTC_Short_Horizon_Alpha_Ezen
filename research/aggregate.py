"""Stream the collector's raw Parquet into 1-second bars, one hour at a time.

Why: at ~3,000 msgs/s the raw data is hundreds of millions of rows, far more than fits
in RAM. Everything we model lives on the 1-second grid, so we reduce once, in chunks.

Binning rule (the information boundary): an event with receive time ts_local belongs to
the bar stamped t = ceil(ts_local to the next whole second), i.e. bar t holds exactly
the events in (t-1s, t]. So everything in bar t was received at or before t.

Quote bars: last quote in the bar, plus the sum of order-flow-imbalance terms e_n
(Cont-Kukanov-Stoikov; formula in the brief, Appendix A) and the quote count.
Trade bars: signed volume (+ aggressor buy, - aggressor sell), total volume, count.
"""
from __future__ import annotations

import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from .load import clean_bbo

US = 1_000_000
HOUR_US = 3600 * US
_ID = {"bookTicker": "update_id", "aggTrade": "agg_id"}


def _ceil_s(ts):
    return ((ts + US - 1) // US) * US


def _group_starts(t):
    return np.flatnonzero(np.r_[True, t[1:] != t[:-1]])


def quote_bars(q: pd.DataFrame, prev: dict | None = None):
    """q: cleaned quotes sorted by ts_local. prev: last quote of the previous chunk (for OFI)."""
    cols = ["t_us", "bid_px", "ask_px", "bid_qty", "ask_qty", "q_ts", "ofi", "n_quotes"]
    if len(q) == 0:
        return pd.DataFrame({c: [] for c in cols}), prev
    ts = q.ts_local.to_numpy(np.int64)
    bp, bq = q.bid_px.to_numpy(float), q.bid_qty.to_numpy(float)
    ap, aq = q.ask_px.to_numpy(float), q.ask_qty.to_numpy(float)
    first = (bp[0], bq[0], ap[0], aq[0]) if prev is None else (
        prev["bid_px"], prev["bid_qty"], prev["ask_px"], prev["ask_qty"])
    pbp, pbq = np.r_[first[0], bp[:-1]], np.r_[first[1], bq[:-1]]
    pap, paq = np.r_[first[2], ap[:-1]], np.r_[first[3], aq[:-1]]
    e = (np.where(bp >= pbp, bq, 0.0) - np.where(bp <= pbp, pbq, 0.0)
         - np.where(ap <= pap, aq, 0.0) + np.where(ap >= pap, paq, 0.0))
    t = _ceil_s(ts)
    st = _group_starts(t)
    last = np.r_[st[1:] - 1, len(t) - 1]
    bars = pd.DataFrame({
        "t_us": t[last], "bid_px": bp[last], "ask_px": ap[last],
        "bid_qty": bq[last], "ask_qty": aq[last], "q_ts": ts[last],
        "ofi": np.add.reduceat(e, st), "n_quotes": np.diff(np.r_[st, len(t)]),
    })
    new_prev = {"bid_px": bp[-1], "bid_qty": bq[-1], "ask_px": ap[-1], "ask_qty": aq[-1]}
    return bars, new_prev


def trade_bars(tr: pd.DataFrame) -> pd.DataFrame:
    cols = ["t_us", "signed_qty", "tot_qty", "n_trades"]
    if len(tr) == 0:
        return pd.DataFrame({c: [] for c in cols})
    ts = tr.ts_local.to_numpy(np.int64)
    qty = tr.qty.to_numpy(float)
    # is_buyer_maker=True -> the buyer was resting, so the AGGRESSOR sold: negative flow
    signed = qty * np.where(tr.is_buyer_maker.to_numpy(bool), -1.0, 1.0)
    t = _ceil_s(ts)
    st = _group_starts(t)
    return pd.DataFrame({
        "t_us": t[st], "signed_qty": np.add.reduceat(signed, st),
        "tot_qty": np.add.reduceat(qty, st), "n_trades": np.diff(np.r_[st, len(t)]),
    })


def bars_from_frames(spot_bbo, perp_bbo, spot_tr, perp_tr) -> dict:
    """In-memory version of the whole reduction (used by tests and small samples)."""
    def sorted_(df):
        return df.sort_values("ts_local", kind="stable").reset_index(drop=True)
    return {
        "spot_q": quote_bars(clean_bbo(sorted_(spot_bbo)))[0],
        "perp_q": quote_bars(clean_bbo(sorted_(perp_bbo)))[0],
        "spot_t": trade_bars(sorted_(spot_tr)),
        "perp_t": trade_bars(sorted_(perp_tr)),
    }


def _files_by_hour(stream_dir: Path) -> dict:
    out = defaultdict(list)
    for f in stream_dir.glob("date=*/hour=*/*.parquet"):
        d, h = f.parent.parent.name[5:], f.parent.name[5:]
        hs = datetime.strptime(f"{d} {h}", "%Y-%m-%d %H").replace(tzinfo=timezone.utc)
        out[int(hs.timestamp()) * US].append(str(f))
    return out


def aggregate_stream(data_dir, venue: str, stream: str, start_us=None, end_us=None, verbose=True):
    """Reduce one venue/stream to 1-second bars. end_us keeps the frozen holdout unread.

    Files are partitioned by the hour of their FIRST row, so a minute-file can spill up to ~60 s
    into the next hour: window W therefore reads the file dirs for hours W-1 and W.
    Returns (bars, stats).
    """
    stream_dir = Path(data_dir) / f"venue={venue}" / f"stream={stream}"
    by_hour = _files_by_hour(stream_dir)
    if not by_hour:
        raise FileNotFoundError(f"no parquet under {stream_dir}")
    lo, hi = min(by_hour), max(by_hour) + 2 * HOUR_US
    if start_us is not None:
        lo = max(lo, (int(start_us) // HOUR_US) * HOUR_US)
    if end_us is not None:
        hi = min(hi, int(end_us))
    cols = (["ts_local", "update_id", "bid_px", "bid_qty", "ask_px", "ask_qty"] if stream == "bookTicker"
            else ["ts_local", "agg_id", "qty", "is_buyer_maker"])
    out, prev = [], None
    stats = defaultdict(int)
    t0 = time.time()
    a = lo
    while a < hi:
        b = min(a + HOUR_US, hi)
        files = by_hour.get(a - HOUR_US, []) + by_hour.get(a, [])
        if files:
            fl = (ds.field("ts_local") > a) & (ds.field("ts_local") <= b)
            df = ds.dataset(files, format="parquet").to_table(columns=cols, filter=fl).to_pandas()
            n0 = len(df)
            df = df.sort_values("ts_local", kind="stable").drop_duplicates(_ID[stream]).reset_index(drop=True)
            stats["raw_rows"] += n0
            stats["duplicates_dropped"] += n0 - len(df)
            if stream == "bookTicker":
                df = clean_bbo(df)
                stats["crossed_dropped"] += df.attrs["n_dropped_crossed"]
                stats["zero_spread_rows"] += df.attrs["n_zero_spread_kept"]
                bars, prev = quote_bars(df, prev)
            else:
                bars = trade_bars(df)
            if len(bars):
                out.append(bars)
            if verbose:
                print(f"  {venue}/{stream} {datetime.fromtimestamp(a / US, tz=timezone.utc):%Y-%m-%d %H:%M} "
                      f"rows={n0:,} ({time.time() - t0:.0f}s)", flush=True)
        a = b
    bars = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return bars, dict(stats)


def aggregate_all(data_dir, out_dir, end_us=None, start_us=None) -> dict:
    """All four streams -> bars/*.parquet. Pass end_us=HOLDOUT_START_US during development."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = {"spot_q": ("binance_spot", "bookTicker"), "perp_q": ("binance_um", "bookTicker"),
            "spot_t": ("binance_spot", "aggTrade"), "perp_t": ("binance_um", "aggTrade")}
    bars, report = {}, {}
    for k, (venue, stream) in spec.items():
        bars[k], report[k] = aggregate_stream(data_dir, venue, stream, start_us, end_us)
        bars[k].to_parquet(out_dir / f"{k}.parquet")
    return {"bars": bars, "report": report}


def load_bars(out_dir) -> dict:
    return {k: pd.read_parquet(Path(out_dir) / f"{k}.parquet") for k in ("spot_q", "perp_q", "spot_t", "perp_t")}
