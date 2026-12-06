"""Load collector Parquet output and build the 1-second grid (information-boundary safe).

All times are int64 microseconds UTC. The grid and every feature use ts_local
(receive time), never ts_exchange: that is what you would really have had.

Grid rule (brief 3.2): the value at grid point t is the LAST quote with
ts_local <= t. A quote arriving exactly at t is included; one arriving after t is not.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

US = 1_000_000

_ID_COL = {"bookTicker": "update_id", "aggTrade": "agg_id"}


def read_stream(data_dir, venue: str, stream: str, start_us=None, end_us=None) -> pd.DataFrame:
    """Read one venue/stream from the collector's hive-partitioned Parquet.

    Sorted by ts_local, exact duplicates (same id) dropped. start_us/end_us filter on ts_local
    (inclusive) so you can keep the frozen holdout out of memory entirely.
    """
    path = Path(data_dir) / f"venue={venue}" / f"stream={stream}"
    dataset = ds.dataset(str(path), format="parquet", partitioning="hive")
    flt = None
    if start_us is not None:
        flt = ds.field("ts_local") >= int(start_us)
    if end_us is not None:
        c = ds.field("ts_local") <= int(end_us)
        flt = c if flt is None else (flt & c)
    df = dataset.to_table(filter=flt).to_pandas()
    df = df.drop(columns=[c for c in ("date", "hour") if c in df.columns])
    df = df.sort_values("ts_local", kind="stable").reset_index(drop=True)
    n0 = len(df)
    df = df.drop_duplicates(subset=[_ID_COL[stream]], keep="first").reset_index(drop=True)
    df.attrs["n_duplicates_dropped"] = n0 - len(df)
    return df


def clean_bbo(bbo: pd.DataFrame) -> pd.DataFrame:
    """Drop unusable quotes (non-positive, non-finite, crossed). Counts go in .attrs."""
    ok_num = np.isfinite(bbo[["bid_px", "ask_px", "bid_qty", "ask_qty"]]).all(axis=1)
    ok_pos = (bbo.bid_px > 0) & (bbo.ask_px > 0)
    crossed = bbo.ask_px < bbo.bid_px
    keep = ok_num & ok_pos & ~crossed
    out = bbo[keep].reset_index(drop=True)
    out.attrs.update(
        n_dropped_nonfinite_or_nonpositive=int((~(ok_num & ok_pos)).sum()),
        n_dropped_crossed=int((ok_num & ok_pos & crossed).sum()),
        n_zero_spread_kept=int((out.ask_px == out.bid_px).sum()),
        n_duplicates_dropped=bbo.attrs.get("n_duplicates_dropped", 0),
    )
    return out


def build_grid(bbo: pd.DataFrame, start_us=None, end_us=None, max_stale_s: float = 5.0) -> pd.DataFrame:
    """1-second grid on ts_local with the last quote at or before each grid point.

    Columns: t_us, bid_px, ask_px, bid_qty, ask_qty, q_ts (receive time of that quote),
    age_s (t - q_ts), valid, mid. Grid points whose last quote is older than max_stale_s
    (i.e. inside a data gap) have valid=False and mid=NaN. They are dropped from labels,
    not forward-filled; quantify them with grid_report().
    """
    b = bbo[["ts_local", "bid_px", "ask_px", "bid_qty", "ask_qty"]].sort_values("ts_local", kind="stable")
    first, last = int(b.ts_local.iloc[0]), int(b.ts_local.iloc[-1])
    lo = first if start_us is None else max(int(start_us), first)
    hi = last if end_us is None else min(int(end_us), last)
    start = -(-lo // US) * US          # ceil to whole second
    end = (hi // US) * US              # floor to whole second
    t = np.arange(start, end + 1, US, dtype=np.int64)
    grid = pd.DataFrame({"t_us": t})
    q = b.assign(q_ts=b.ts_local)
    m = pd.merge_asof(grid, q, left_on="t_us", right_on="ts_local",
                      direction="backward", allow_exact_matches=True)
    m = m.drop(columns=["ts_local"])
    m["age_s"] = (m.t_us - m.q_ts) / US
    m["valid"] = m.q_ts.notna() & (m.age_s <= max_stale_s)
    m["mid"] = np.where(m.valid, (m.bid_px + m.ask_px) / 2.0, np.nan)
    m.index = pd.to_datetime(m.t_us, unit="us", utc=True)
    m.index.name = "t"
    return m


def grid_report(grid: pd.DataFrame) -> dict:
    """Quantify grid points lost to gaps (report this in the README)."""
    bad = ~grid["valid"].to_numpy()
    longest = cur = 0
    for x in bad:
        cur = cur + 1 if x else 0
        longest = max(longest, cur)
    return {
        "grid_points": int(len(grid)),
        "invalid_points": int(bad.sum()),
        "invalid_pct": float(100 * bad.mean()) if len(grid) else float("nan"),
        "longest_invalid_run_s": int(longest),
    }
