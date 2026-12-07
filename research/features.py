"""Causal features on the 1-second grid, built from the 1-second bars (aggregate.py).

Every feature at grid time t uses only bars stamped <= t, i.e. only events with
ts_local <= t. Rolling windows are trailing; shifts are positive (look back). Nothing is
fitted here: scaling happens inside the model pipeline, on training data only.

Mechanisms (the brief asks for a story behind each feature):
  qi_spot, wdev_bp     queue imbalance / size-weighted mid: a thin side is eaten first
  ofi5, ofi30          order-flow imbalance (Cont et al.): flow of changes at the touch
  tfi*_spot/perp       signed trade flow: aggressive buying pushes the mid
  perp_lead5, basis*   does the perp (leverage venue) move before spot?
  rv30, spread_bp      regime: volatility and cost of crossing
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .labels import add_labels

US = 1_000_000

FEATURES = [
    "qi_spot", "wdev_bp", "spread_bp", "qi_perp",
    "ofi5", "ofi30",
    "tfi5_spot", "tfi30_spot", "tfi5_perp", "tfi30_perp", "vol30_spot",
    "ret1", "ret5", "perp_lead5", "basis_bp", "basis_chg5",
    "rv30",
]


def _quote_grid(qb: pd.DataFrame, t_index: np.ndarray, max_stale_s: float) -> pd.DataFrame:
    """Last quote at or before each grid second (carried forward), with its age and validity."""
    g = qb.drop_duplicates("t_us").set_index("t_us").reindex(t_index)
    g[["bid_px", "ask_px", "bid_qty", "ask_qty", "q_ts"]] = g[["bid_px", "ask_px", "bid_qty", "ask_qty", "q_ts"]].ffill()
    g["ofi"] = g["ofi"].fillna(0.0)
    g["age_s"] = (t_index - g["q_ts"]) / US
    g["valid"] = g["q_ts"].notna() & (g["age_s"] <= max_stale_s)
    g["mid"] = np.where(g["valid"], (g["bid_px"] + g["ask_px"]) / 2.0, np.nan)
    return g


def _trade_grid(tb: pd.DataFrame, t_index: np.ndarray) -> pd.DataFrame:
    g = tb.drop_duplicates("t_us").set_index("t_us").reindex(t_index)
    return g[["signed_qty", "tot_qty"]].fillna(0.0)


def _tfi(tg: pd.DataFrame, w: int) -> pd.Series:
    s = tg["signed_qty"].rolling(w, min_periods=w).sum()
    v = tg["tot_qty"].rolling(w, min_periods=w).sum()
    return (s / v).where(v > 0, 0.0)


def build_features(bars: dict, max_stale_s: float = 5.0) -> pd.DataFrame:
    """bars: dict(spot_q, perp_q, spot_t, perp_t) from aggregate.py. Returns one row per second."""
    sq = bars["spot_q"]
    t = np.arange(int(sq.t_us.min()), int(sq.t_us.max()) + 1, US, dtype=np.int64)
    sg, pg = _quote_grid(sq, t, max_stale_s), _quote_grid(bars["perp_q"], t, max_stale_s)
    st, pt = _trade_grid(bars["spot_t"], t), _trade_grid(bars["perp_t"], t)

    f = pd.DataFrame({"t_us": t}, index=pd.to_datetime(t, unit="us", utc=True))
    f.index.name = "t"
    mid = pd.Series(sg["mid"].to_numpy(), index=f.index)
    pmid = pd.Series(pg["mid"].to_numpy(), index=f.index)
    bq, aq = sg["bid_qty"].to_numpy(), sg["ask_qty"].to_numpy()
    bp, ap = sg["bid_px"].to_numpy(), sg["ask_px"].to_numpy()

    f["mid"] = mid
    f["valid"] = sg["valid"].to_numpy()
    both = pd.Series((sg["valid"] & pg["valid"]).to_numpy(), index=f.index).astype(float)
    # features are only trustworthy if both books were live for the whole trailing 30 s
    f["feat_ok"] = both.rolling(31, min_periods=31).min() == 1

    f["qi_spot"] = (bq - aq) / (bq + aq)
    wmid = (bp * aq + ap * bq) / (bq + aq)                  # weight each price by the OPPOSITE size
    f["wdev_bp"] = 1e4 * (wmid - mid.to_numpy()) / mid.to_numpy()
    f["spread_bp"] = 1e4 * (ap - bp) / mid.to_numpy()
    pbq, paq = pg["bid_qty"].to_numpy(), pg["ask_qty"].to_numpy()
    f["qi_perp"] = (pbq - paq) / (pbq + paq)

    ofi = pd.Series(sg["ofi"].to_numpy(), index=f.index)
    f["ofi5"] = ofi.rolling(5, min_periods=5).sum()
    f["ofi30"] = ofi.rolling(30, min_periods=30).sum()

    for name, tg in (("spot", st), ("perp", pt)):
        tg.index = f.index
        f[f"tfi5_{name}"] = _tfi(tg, 5)
        f[f"tfi30_{name}"] = _tfi(tg, 30)
    f["vol30_spot"] = np.log1p(st["tot_qty"].rolling(30, min_periods=30).sum())

    lm, lpm = np.log(mid), np.log(pmid)
    f["ret1"] = 1e4 * (lm - lm.shift(1))
    f["ret5"] = 1e4 * (lm - lm.shift(5))
    f["perp_lead5"] = 1e4 * (lpm - lpm.shift(5)) - f["ret5"]
    basis = 1e4 * (pmid - mid) / mid
    f["basis_bp"] = basis
    f["basis_chg5"] = basis - basis.shift(5)
    r1 = lm.diff()
    f["rv30"] = 1e4 * np.sqrt((r1 ** 2).rolling(30, min_periods=30).sum())
    return f


def make_dataset(bars: dict, max_stale_s: float = 5.0) -> pd.DataFrame:
    """Features + labels y5, y30. Rows with feat_ok False or NaN features must be dropped by the caller."""
    return add_labels(build_features(bars, max_stale_s))
