import json

import numpy as np
import pandas as pd
import pytest

from research.extension import (breakeven_curve, calibration, move_predictability, regime_table,
                                session_table, validation_comparison)
from research.models import US
from research.quality import collector_gaps


def toy(n=12000, seed=0, signal=0.5, move_signal=1.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    rv = np.abs(rng.normal(size=n)) + 0.1
    moved = rng.random(n) < 1 / (1 + np.exp(-(move_signal * (rv - 0.8))))
    y = np.where(moved, signal * x[:, 0] + rng.normal(size=n), 0.0)
    return pd.DataFrame({"t_us": np.arange(n, dtype=np.int64) * US, "a": x[:, 0], "b": x[:, 1], "c": x[:, 2],
                         "rv30": rv, "spread_bp": np.abs(rng.normal(size=n)), "y5": y, "y30": y, "feat_ok": True})


F = ["a", "b", "c", "rv30", "spread_bp"]


def test_move_is_predictable_from_activity_and_direction_from_signal():
    tab, prevalence = move_predictability(toy(), F, 5)
    assert 0 < prevalence < 1
    assert tab.loc["move | all features", "auc"] > 0.6
    assert tab.loc["direction | all features (moved rows)", "auc"] > 0.55


def test_validation_comparison_shows_three_schemes():
    d = toy(n=6000)
    # make labels autocorrelated like real overlapping returns, so shuffled CV can memorise neighbours
    d["y5"] = d["y5"].rolling(5, min_periods=1).mean()
    out = validation_comparison(d, F, 5, model_name="hgb")
    assert len(out) == 3 and out.n.min() > 1000


def test_regime_session_calibration_breakeven():
    rng = np.random.default_rng(1)
    n = 9000
    t = (np.arange(n) * US + 3600 * 3 * US).astype(np.int64)
    y = rng.normal(size=n)
    preds = pd.DataFrame({"t_us": t, "y": y, "yhat": 0.3 * y + rng.normal(size=n), "fold": 0})
    df = pd.DataFrame({"t_us": t, "rv30": rng.random(n)})
    rt = regime_table(preds, df, 5, "rv30", 3)
    assert len(rt) == 3
    assert len(session_table(preds, 5)) >= 1
    cal = calibration(preds, 5)
    assert len(cal) == 10 and cal.mean_y_bp.iloc[-1] > cal.mean_y_bp.iloc[0]       # monotone-ish by construction
    curve, summ = breakeven_curve(preds, 5)
    assert curve.shape[0] == 11 and (summ.gross_bp_per_trade > 0).all()
    top = summ.loc["top 5%", "breakeven_cost_bp"]
    assert summ.loc["top 100%", "breakeven_cost_bp"] < top                           # stronger predictions earn more per trade
    # net = gross - cost: zero cost equals gross, breakeven cost zeroes the net
    assert curve.iloc[0, 0] == pytest.approx(summ.iloc[0].gross_bp_per_trade)


def test_collector_gaps_from_events(tmp_path):
    ev = [{"type": "start", "ts_local": 0},
          {"type": "connect", "conn": "spot", "ts_local": 1 * US},
          {"type": "disconnect", "conn": "spot", "reason": "stall", "ts_local": 100 * US},
          {"type": "connect", "conn": "spot", "ts_local": 107 * US}]
    p = tmp_path / "events.jsonl"
    p.write_text("\n".join(json.dumps(e) for e in ev))
    g = collector_gaps(p)
    assert len(g) == 1 and g.seconds.iloc[0] == pytest.approx(7.0)
