"""Reusable causality check: truncation invariance.

A feature at time t is legal only if it is unchanged when every event with
ts_local > t is deleted. So: build features on the full raw data, build again on
data truncated at `cut_us`, and require identical values at all t <= cut_us.
Centered windows, right-closed resampling, full-sample scalers and off-by-one
indexing all fail this test. Use it on every feature builder you write.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def check_causal(build, raw: dict, cut_us: int, time_col: str = "t_us", atol: float = 1e-9) -> int:
    """build(raw: dict[str, DataFrame]) -> DataFrame with a `t_us` column and numeric features.

    Returns the number of rows compared. Raises AssertionError on any mismatch.
    """
    full = build(raw)
    trunc_raw = {k: v[v["ts_local"] <= cut_us] for k, v in raw.items()}
    trunc = build(trunc_raw)

    a = full[full[time_col] <= cut_us].set_index(time_col)
    b = trunc[trunc[time_col] <= cut_us].set_index(time_col)
    common = a.index.intersection(b.index)
    assert len(common) > 0, "no overlapping rows to compare; cut_us too early?"
    cols = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])]
    for c in cols:
        x, y = a.loc[common, c].to_numpy(float), b.loc[common, c].to_numpy(float)
        same = np.isclose(x, y, atol=atol, rtol=0, equal_nan=True)
        assert same.all(), (
            f"LEAK in column {c!r}: {(~same).sum()} of {len(common)} rows change when the "
            f"future (ts_local > cut) is removed; first at t_us={common[~same][0]}"
        )
    return len(common)
