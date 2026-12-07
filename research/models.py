"""Models, time-ordered validation with purging, metrics, and the one-shot holdout.

Overlapping labels (brief 3.4): y(t) and y(t+1) share h-1 seconds of the same future, so
samples are far from independent. Three defences, all used here:
  1. PURGE: training rows within `gap_s` (>= the longest horizon) before a validation
     block are dropped, so no training label overlaps the validation period.
  2. Walk-forward folds are time-ordered (train strictly before validate): no shuffling.
  3. Metrics are also reported on a NON-OVERLAPPING subsample (every h-th second) and per
     fold, to show how much of the number is real versus autocorrelation.
Scalers live inside the pipeline, so they are fitted on training rows only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

US = 1_000_000
THETA = {5: 1.0, 30: 3.0}             # bp; |y| > theta for directional accuracy
THETA_GRID = (0.5, 1.0, 2.0, 3.0, 5.0)


def _clip5(x):
    return np.clip(x, -5.0, 5.0)


def make_model(name: str = "ridge", alpha: float = 1000.0):
    if name == "ridge":
        return make_pipeline(StandardScaler(), FunctionTransformer(_clip5), Ridge(alpha=alpha))
    if name == "hgb":      # the single "what did complexity buy?" comparison
        return HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05,
                                             min_samples_leaf=2000, l2_regularization=1.0, random_state=0)
    raise ValueError(name)


def metrics(y, yhat, theta: float) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    out = {"n": int(len(y))}
    den = float(np.sum(y ** 2))
    out["r2_zero"] = 1.0 - float(np.sum((y - yhat) ** 2)) / den if den > 0 else np.nan
    out["rmse_bp"] = float(np.sqrt(np.mean((y - yhat) ** 2))) if len(y) else np.nan
    if len(y) > 2 and np.std(yhat) > 0 and np.std(y) > 0:
        s_y, s_p = pd.Series(y), pd.Series(yhat)
        out["ic"], out["ic_spearman"] = float(s_y.corr(s_p)), float(s_y.corr(s_p, method="spearman"))
    else:
        out["ic"] = out["ic_spearman"] = np.nan
    m = np.abs(y) > theta
    out["theta_bp"], out["n_moves"] = theta, int(m.sum())
    out["dir_acc"] = float(np.mean(np.sign(yhat[m]) == np.sign(y[m]))) if m.any() else np.nan
    return out


def clean_rows(df: pd.DataFrame, feats, target) -> pd.DataFrame:
    d = df[df["feat_ok"]].dropna(subset=list(feats) + [target])
    return d


def time_folds(d: pd.DataFrame, n_folds=4, gap_s=60, first_frac=0.4):
    """Yield (k, train, validation): expanding window, time-ordered, purged by gap_s seconds."""
    t = d["t_us"].to_numpy()
    edges = t.min() + (t.max() - t.min()) * np.linspace(first_frac, 1.0, n_folds + 1)
    for k in range(n_folds):
        vs, ve = edges[k], edges[k + 1]
        tr = d[d["t_us"] < vs - gap_s * US]
        va = d[(d["t_us"] >= vs) & ((d["t_us"] < ve) if k < n_folds - 1 else (d["t_us"] <= ve))]
        if len(tr) < 1000 or len(va) < 100:
            continue
        yield k, tr, va


def walk_forward(df, feats, h: int, model_name="ridge", alpha=1000.0,
                 n_folds=4, gap_s=60, first_frac=0.4):
    """Expanding-window, purged, time-ordered validation. Returns (preds, per-fold metrics)."""
    assert gap_s >= 30, "gap must cover the longest label horizon"
    target = f"y{h}"
    d = clean_rows(df, feats, target)
    parts, rows = [], []
    for k, tr, va in time_folds(d, n_folds, gap_s, first_frac):
        mdl = make_model(model_name, alpha).fit(tr[feats].to_numpy(), tr[target].to_numpy())
        p = pd.DataFrame({"t_us": va["t_us"].to_numpy(), "y": va[target].to_numpy(),
                          "yhat": mdl.predict(va[feats].to_numpy()), "fold": k})
        parts.append(p)
        rows.append({"fold": k, "n_train": len(tr), **metrics(p.y, p.yhat, THETA[h])})
    return pd.concat(parts, ignore_index=True), pd.DataFrame(rows).set_index("fold")


def summarise(preds: pd.DataFrame, h: int) -> dict:
    """Pooled metrics, non-overlapping-subsample metrics, theta sensitivity."""
    pooled = metrics(preds.y, preds.yhat, THETA[h])
    sub = preds[(preds.t_us // US) % h == 0]
    nonoverlap = metrics(sub.y, sub.yhat, THETA[h])
    sens = pd.DataFrame([metrics(preds.y, preds.yhat, th) for th in THETA_GRID]).set_index("theta_bp")
    return {"pooled": pooled, "nonoverlap": nonoverlap, "theta_sensitivity": sens[["n_moves", "dir_acc"]]}


def split_holdout(df: pd.DataFrame, holdout_start_us: int, max_h: int = 30):
    """Development rows end `max_h` s before the holdout so no dev label reaches into it."""
    dev = df[df["t_us"] <= holdout_start_us - max_h * US]
    hold = df[df["t_us"] >= holdout_start_us]
    return dev, hold


def evaluate_holdout_once(dev, hold, feats, h, model_name="ridge", alpha=1000.0,
                          lock_path=None):
    """Fit on all development rows, score the holdout ONCE. Refuses to run twice.

    Commit the resulting lock file: it is the audit trail that you evaluated only once.
    """
    lock = Path(lock_path or f"HOLDOUT_USED_{h}s.json")   # one lock per horizon's model
    if lock.exists():
        raise RuntimeError(f"{lock} exists: the holdout was already evaluated. Say so in the README.")
    target = f"y{h}"
    tr, te = clean_rows(dev, feats, target), clean_rows(hold, feats, target)
    mdl = make_model(model_name, alpha).fit(tr[feats].to_numpy(), tr[target].to_numpy())
    p = pd.DataFrame({"t_us": te["t_us"].to_numpy(), "y": te[target].to_numpy(),
                      "yhat": mdl.predict(te[feats].to_numpy())})
    res = {"horizon_s": h, "model": model_name, "alpha": alpha, "n_train": len(tr),
           "pooled": metrics(p.y, p.yhat, THETA[h]),
           "nonoverlap": metrics(p[(p.t_us // US) % h == 0].y, p[(p.t_us // US) % h == 0].yhat, THETA[h]),
           "evaluated_at_unix": time.time()}
    lock.write_text(json.dumps(res, indent=2, default=float))
    return res, p
