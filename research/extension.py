"""Research extensions, all on PRE-HOLDOUT data and the purged walk-forward folds.

  move_predictability   idea 8: is "does the quote move" easier to predict than "which way"?
  validation_comparison idea 14: same model, three validation schemes: does the answer change?
  regime_table          idea 6: where (volatility tercile, session) is there anything to predict?
  calibration           does a bigger prediction mean a bigger realised move?
  breakeven_curve       sec 5.3: net bp per trade versus an assumed round-trip cost
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .models import THETA, US, _clip5, clean_rows, make_model, metrics, time_folds


def _auc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan


def _make_clf(C=1.0):
    return make_pipeline(StandardScaler(), FunctionTransformer(_clip5), LogisticRegression(C=C, max_iter=500))


# ---------------------------------------------------------------- idea 8
def move_predictability(df, feats, h, base_feats=("rv30", "spread_bp"), n_folds=4, gap_s=60, first_frac=0.4):
    """AUC for (a) 'mid moved at all within h s' and (b) 'direction, given it moved'.

    The 'rv30 + spread only' model is the yardstick for (a): how much do book and flow features add
    beyond simply knowing how active and how wide the market is?
    """
    target = f"y{h}"
    d = clean_rows(df, feats, target)
    d = d.assign(move=(d[target] != 0).astype(int), up=(d[target] > 0).astype(int))
    tasks = [("move | all features", list(feats), "move", False),
             ("move | rv30+spread only", list(base_feats), "move", False),
             ("direction | all features (moved rows)", list(feats), "up", True)]
    rows = []
    for name, cols, tgt, only_moved in tasks:
        preds = []
        for k, tr, va in time_folds(d, n_folds, gap_s, first_frac):
            if only_moved:
                tr, va = tr[tr.move == 1], va[va.move == 1]
            m = _make_clf().fit(tr[cols].to_numpy(), tr[tgt].to_numpy())
            preds.append(pd.DataFrame({"t_us": va.t_us.to_numpy(), "z": va[tgt].to_numpy(),
                                       "p": m.predict_proba(va[cols].to_numpy())[:, 1], "fold": k}))
        p = pd.concat(preds, ignore_index=True)
        sub = p[(p.t_us // US) % h == 0]
        fold_auc = p.groupby("fold").apply(lambda g: _auc(g.z, g.p), include_groups=False)
        rows.append({"task": name, "auc": _auc(p.z, p.p), "auc_nonoverlap": _auc(sub.z, sub.p),
                     "auc_min_fold": float(fold_auc.min()), "auc_max_fold": float(fold_auc.max()),
                     "n": len(p), "base_rate": float(p.z.mean())})
    return pd.DataFrame(rows).set_index("task"), float(d.move.mean())


# ---------------------------------------------------------------- idea 14
def _oof(d, feats, target, model_name, alpha, folds):
    parts = []
    for tr, va in folds:
        m = make_model(model_name, alpha).fit(tr[feats].to_numpy(), tr[target].to_numpy())
        parts.append(pd.DataFrame({"y": va[target].to_numpy(), "yhat": m.predict(va[feats].to_numpy())}))
    return pd.concat(parts, ignore_index=True)


def validation_comparison(df, feats, h, model_name="hgb", alpha=1000.0, n_folds=4, seed=0):
    """Same model, three schemes. If the verdict flips, that is the finding (and which scheme you trust).

    purged walk-forward      train strictly before validation, 60 s purge   <- the one to trust
    walk-forward, no purge   same, gap 0: training labels overlap validation
    shuffled 5-fold          random rows: neighbours of a validation row sit in training
    """
    target = f"y{h}"
    d = clean_rows(df, feats, target).reset_index(drop=True)
    schemes = {
        "purged walk-forward (trust this)": [(tr, va) for _, tr, va in time_folds(d, n_folds, 60)],
        "walk-forward, no purge": [(tr, va) for _, tr, va in time_folds(d, n_folds, 0)],
        "shuffled 5-fold (leaky)": [(d.iloc[a], d.iloc[b]) for a, b in
                                     KFold(5, shuffle=True, random_state=seed).split(d)],
    }
    rows = []
    for name, folds in schemes.items():
        p = _oof(d, feats, target, model_name, alpha, folds)
        m = metrics(p.y, p.yhat, THETA[h])
        rows.append({"scheme": name, "n": m["n"], "r2_zero": m["r2_zero"], "ic": m["ic"], "dir_acc": m["dir_acc"]})
    return pd.DataFrame(rows).set_index("scheme")


# ---------------------------------------------------------------- idea 6
def regime_table(preds: pd.DataFrame, df: pd.DataFrame, h: int, by="rv30", q=3) -> pd.DataFrame:
    """Metrics within quantile bins of a feature (descriptive: bin edges use the whole validation sample)."""
    p = preds.merge(df[["t_us", by]], on="t_us", how="left").dropna(subset=[by])
    p["bin"] = pd.qcut(p[by], q, labels=False, duplicates="drop")
    rows = []
    for b, g in p.groupby("bin"):
        rows.append({f"{by}_bin": int(b), f"{by}_lo": g[by].min(), f"{by}_hi": g[by].max(),
                     **metrics(g.y, g.yhat, THETA[h])})
    return pd.DataFrame(rows).set_index(f"{by}_bin")


def session_table(preds: pd.DataFrame, h: int) -> pd.DataFrame:
    hour = (preds.t_us // US // 3600) % 24
    sess = pd.cut(hour, [-1, 7, 15, 23], labels=["Asia 00-08 UTC", "Europe 08-16 UTC", "US 16-24 UTC"])
    rows = [{"session": s, **metrics(g.y, g.yhat, THETA[h])} for s, g in preds.groupby(sess, observed=True)]
    return pd.DataFrame(rows).set_index("session")


# ---------------------------------------------------------------- calibration
def calibration(preds: pd.DataFrame, h: int, n=10) -> pd.DataFrame:
    """Mean realised move per prediction decile. Standard error uses n/h effective samples (overlap)."""
    p = preds.copy()
    p["decile"] = pd.qcut(p.yhat.rank(method="first"), n, labels=False)
    g = p.groupby("decile").agg(mean_pred_bp=("yhat", "mean"), mean_y_bp=("y", "mean"),
                                std_y=("y", "std"), n=("y", "size"))
    g["se_bp"] = g.std_y / np.sqrt(g.n / h)
    return g.drop(columns="std_y")


# ---------------------------------------------------------------- sec 5.3
def breakeven_curve(preds: pd.DataFrame, h: int, quantiles=(0.0, 0.8, 0.95), costs=np.arange(0, 5.01, 0.5)):
    """Net bp per trade versus round-trip cost, one position at a time (entries every h seconds).

    Rule: hold sign(yhat) for h seconds if |yhat| is above the given quantile of |yhat|, else flat.
    Fills at the mid with zero slippage, an OPTIMISTIC assumption. A taker pays about 5 bp round trip;
    break-even cost is where the line crosses zero.
    """
    p = preds[(preds.t_us // US) % h == 0].copy()
    curve, summ = {}, []
    for q in quantiles:
        thr = p.yhat.abs().quantile(q) if q > 0 else -1.0
        pos = np.where(p.yhat.abs() > thr, np.sign(p.yhat), 0.0)
        gross = (pos * p.y)[pos != 0]
        n = len(gross)
        curve[f"top {100 * (1 - q):g}%"] = [float(gross.mean() - c) if n else np.nan for c in costs]
        summ.append({"traded": f"top {100 * (1 - q):g}%", "n_trades": n,
                     "gross_bp_per_trade": float(gross.mean()) if n else np.nan,
                     "t_stat": float(gross.mean() / (gross.std() / np.sqrt(n))) if n > 2 and gross.std() > 0 else np.nan,
                     "breakeven_cost_bp": float(gross.mean()) if n else np.nan})
    return pd.DataFrame(curve, index=pd.Index(costs, name="round_trip_cost_bp")), pd.DataFrame(summ).set_index("traded")
