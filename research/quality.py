"""Data-quality summary for the README (brief sec 2.5): volume, uptime, gaps, message rates, anomalies."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

US = 1_000_000


def collector_gaps(events_path) -> pd.DataFrame:
    """Disconnect -> next connect per connection, from the collector's events.jsonl."""
    ev = [json.loads(line) for line in Path(events_path).read_text().splitlines() if line.strip()]
    rows, open_ = [], {}
    for e in sorted(ev, key=lambda e: e["ts_local"]):
        c = e.get("conn")
        if e["type"] == "disconnect":
            open_[c] = e
        elif e["type"] == "connect" and c in open_:
            d = open_.pop(c)
            rows.append({"conn": c, "start_us": d["ts_local"], "seconds": (e["ts_local"] - d["ts_local"]) / US,
                         "reason": d.get("reason", "")[:80]})
    return pd.DataFrame(rows, columns=["conn", "start_us", "seconds", "reason"])


def quality_report(df: pd.DataFrame, bars: dict, events_path=None) -> dict:
    """df: output of make_dataset (pre-holdout). bars: dict from load_bars."""
    span_s = (df.t_us.iloc[-1] - df.t_us.iloc[0]) / US
    inv = ~df["valid"].to_numpy()
    longest = cur = 0
    for x in inv:
        cur = cur + 1 if x else 0
        longest = max(longest, cur)
    rep = {
        "span_hours": span_s / 3600,
        "grid_points": int(len(df)), "spot_invalid_pct": float(100 * inv.mean()),
        "longest_invalid_run_s": int(longest),
        "usable_feature_rows_pct": float(100 * df["feat_ok"].mean()),
        "msgs_per_s": {k: float(v["n_quotes" if "n_quotes" in v else "n_trades"].sum() / span_s)
                       for k, v in bars.items()},
        "zero_spread_pct_spot": float(100 * (df["spread_bp"] == 0).mean()),
    }
    if events_path and Path(events_path).exists():
        g = collector_gaps(events_path)
        rep["reconnects"] = int(len(g))
        rep["reconnect_gap_s_total"] = float(g.seconds.sum()) if len(g) else 0.0
        rep["reconnect_gap_s_max"] = float(g.seconds.max()) if len(g) else 0.0
        rep["gaps"] = g
    return rep
