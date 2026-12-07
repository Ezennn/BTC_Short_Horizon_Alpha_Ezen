"""Baseline comparison table: ridge at several strengths, plus one gradient-boosted model.

Everything runs on pre-holdout rows with purged walk-forward validation (models.py).
The notebook calls run_baseline_table() and explains the output; the logic lives here.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .features import FEATURES
from .models import summarise, walk_forward

DEFAULT_GRID = [("ridge", 10.0), ("ridge", 1e3), ("ridge", 1e5), ("hgb", 0.0)]


def run_baseline_table(df: pd.DataFrame, feats=FEATURES, horizons=(5, 30), grid=DEFAULT_GRID,
                       n_folds: int = 4, out_csv=None) -> pd.DataFrame:
    """One row per (horizon, model). Compare `ic` to `ic_nonoverlap` and the fold spread."""
    rows = []
    for h in horizons:
        for name, alpha in grid:
            preds, folds = walk_forward(df, feats, h, model_name=name, alpha=alpha, n_folds=n_folds)
            s = summarise(preds, h)
            rows.append({
                "h": h, "model": f"{name}({alpha:g})" if name == "ridge" else name,
                **s["pooled"],
                "ic_nonoverlap": s["nonoverlap"]["ic"],
                "r2_nonoverlap": s["nonoverlap"]["r2_zero"],
                "ic_min_fold": folds.ic.min(), "ic_max_fold": folds.ic.max(),
                "r2_min_fold": folds.r2_zero.min(), "r2_max_fold": folds.r2_zero.max(),
            })
    res = pd.DataFrame(rows)
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(out_csv, index=False)
    return res
