"""Run from the repo root:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest

from research.causal import check_causal
from research.labels import add_labels
from research.load import US, build_grid, clean_bbo


def make_bbo(ts_us, mids, half=0.005):
    mids = np.asarray(mids, float)
    n = len(ts_us)
    return pd.DataFrame({
        "ts_local": np.asarray(ts_us, dtype=np.int64),
        "bid_px": mids - half, "ask_px": mids + half,
        "bid_qty": np.ones(n), "ask_qty": np.ones(n),
    })


def ramp_bbo(seconds=120, step_ms=100):
    ts = np.arange(0, seconds * US + 1, step_ms * 1000, dtype=np.int64)
    return make_bbo(ts, 100 + 0.01 * ts / US)


def test_label_offset_and_sign():
    """y5(t) must use the mid at t+5s, not t+4 or t+6, and positive when the price rises."""
    df = add_labels(build_grid(ramp_bbo()))
    for t in (10, 40, 77):
        row = df[df.t_us == t * US].iloc[0]
        m0, m5, m30 = 100 + 0.01 * t, 100 + 0.01 * (t + 5), 100 + 0.01 * (t + 30)
        assert row["y5"] == pytest.approx(1e4 * np.log(m5 / m0), rel=1e-9)
        assert row["y30"] == pytest.approx(1e4 * np.log(m30 / m0), rel=1e-9)
        assert row["y5"] > 0
    # last h rows have no future -> NaN, never silently filled
    assert df["y5"].iloc[-5:].isna().all() and df["y30"].iloc[-30:].isna().all()
    assert df["y5"].iloc[:-5].notna().all()


def test_grid_uses_last_quote_at_or_before_t():
    """A quote at exactly t counts; a quote after t must not touch the value at t."""
    ts = np.array([0, 1.0, 1.5, 2.0, 3.0]) * US
    bbo = make_bbo(ts, [100, 101, 102, 103, 104])
    g = build_grid(bbo).set_index("t_us")
    assert g.loc[0, "mid"] == pytest.approx(100)
    assert g.loc[1 * US, "mid"] == pytest.approx(101)   # exactly at t: included
    assert g.loc[2 * US, "mid"] == pytest.approx(103)   # quote exactly at 2.0s
    # between quotes the earlier one is held, the later (102 at 1.5s) is NOT visible at t=1s
    assert g.loc[1 * US, "mid"] != pytest.approx(102)


def test_grid_truncation_invariance():
    """Deleting the future must not change the past (random-walk quotes at random times)."""
    rng = np.random.default_rng(0)
    ts = np.sort(rng.integers(0, 300 * US, 4000)).astype(np.int64)
    mids = 100 + np.cumsum(rng.normal(0, 0.01, len(ts)))
    bbo = make_bbo(ts, mids)

    def build(raw):
        return add_labels(build_grid(raw["bbo"]))[["t_us", "mid", "valid", "age_s"]]

    n = check_causal(build, {"bbo": bbo}, cut_us=150 * US)
    assert n > 100


def test_check_causal_catches_a_leak():
    """The checker itself must fail on a deliberately leaky feature (centred window)."""
    bbo = ramp_bbo(60)

    def leaky(raw):
        g = build_grid(raw["bbo"])
        g["leak"] = g["mid"].rolling(5, center=True, min_periods=1).mean()   # uses t+2
        return g[["t_us", "leak"]]

    with pytest.raises(AssertionError, match="LEAK"):
        check_causal(leaky, {"bbo": bbo}, cut_us=30 * US)


def test_gap_makes_labels_nan_not_filled():
    """20s feed outage: grid points in the gap invalid; labels whose window touches it are NaN."""
    ts1 = np.arange(0, 30 * US + 1, 100_000, dtype=np.int64)          # quotes up to 30.0s
    ts2 = np.arange(50 * US, 100 * US + 1, 100_000, dtype=np.int64)    # resume at 50.0s
    ts = np.concatenate([ts1, ts2])
    df = add_labels(build_grid(make_bbo(ts, 100 + 0 * ts), max_stale_s=5.0)).set_index("t_us")
    assert df.loc[30 * US, "y5"] == pytest.approx(0)          # window 30..35 all valid
    assert np.isnan(df.loc[31 * US, "y5"])                    # window reaches invalid t=36
    assert np.isnan(df.loc[49 * US, "y5"])
    assert df.loc[50 * US, "y5"] == pytest.approx(0)
    assert not df.loc[40 * US, "valid"]


def test_clean_bbo_drops_crossed():
    bbo = make_bbo([1, 2, 3], [100, 100, 100])
    bbo.loc[1, ["bid_px", "ask_px"]] = [101.0, 100.0]          # crossed
    out = clean_bbo(bbo)
    assert len(out) == 2 and out.attrs["n_dropped_crossed"] == 1
