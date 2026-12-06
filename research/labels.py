"""Targets: y_h(t) = 1e4 * ln( m(t+h) / m(t) ), h in {5, 30} seconds, on the 1-second grid.

shift(-h) on a REGULAR 1s grid looks h rows = h seconds ahead. The label is the only
thing allowed to use the future; features must never share this code path.

A label is NaN unless every grid point in [t, t+h] is valid (no data gap inside the
window). Gaps are dropped, not filled, per the brief; quantify with label_report().
"""
from __future__ import annotations

import numpy as np
import pandas as pd

US = 1_000_000
HORIZONS = (5, 30)


def add_labels(grid: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    if len(grid) > 1:
        dt = np.diff(grid["t_us"].to_numpy())
        assert (dt == US).all(), "grid must be a regular 1-second grid (shift(-h) assumes it)"
    out = grid.copy()
    logm = np.log(out["mid"])
    bad = (~out["valid"]).astype(float)
    for h in horizons:
        y = 1e4 * (logm.shift(-h) - logm)
        # bad points anywhere in [t, t+h]: rolling window ending at t+h, aligned back to t
        window_bad = bad.rolling(h + 1, min_periods=h + 1).sum().shift(-h)
        y[(window_bad > 0) | window_bad.isna()] = np.nan
        out[f"y{h}"] = y
    return out


def label_report(df: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Per-horizon: usable labels, std (bp) and fraction of exactly-zero labels (idea 8)."""
    rows = []
    for h in horizons:
        y = df[f"y{h}"].dropna()
        rows.append({
            "h_s": h, "n": int(len(y)), "std_bp": float(y.std()),
            "frac_exact_zero": float((y == 0).mean()),
            "frac_abs_gt_1bp": float((y.abs() > 1).mean()),
        })
    return pd.DataFrame(rows).set_index("h_s")
