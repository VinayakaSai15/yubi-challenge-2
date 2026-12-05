import numpy as np
import pandas as pd
import pytest
from src.data import generate
from src.features import build_features, FEATURES
from src.model import ResidualModel
from src.conformal import CQR
from src.run_all import split_trades


@pytest.fixture(scope="module")
def world():
    panel, curve = generate(200, 250, seed=3, shift_size=0.0)
    df = build_features(panel, curve)
    train, cal, test = split_trades(df, 250)
    m = ResidualModel(0.1).fit(train)
    _, lc, hc = m.predict(cal)
    c = CQR(0.1).calibrate(cal.obs_price.values, lc, hc)
    return dict(panel=panel, curve=curve, df=df, train=train, cal=cal, test=test, m=m, c=c)


def test_splits_are_time_ordered(world):
    assert world["train"].day.max() < world["cal"].day.min() <= world["cal"].day.max() < world["test"].day.min()


def test_no_future_leakage_features_identical_on_truncated_history(world):
    D = 150
    short = build_features(world["panel"][world["panel"].day <= D], world["curve"])
    full = world["df"]
    a = short[short.day <= D][FEATURES].reset_index(drop=True)
    b = full[full.day <= D][FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-9)


def test_interval_ordering_and_positive_price(world):
    t = world["test"]
    p, lo, hi = world["m"].predict(t)
    L, U = world["c"].interval(p, lo, hi)
    assert np.all(L <= p) and np.all(p <= U) and np.all(L <= U) and np.all(L > 0)


def test_determinism(world):
    a1 = generate(50, 80, seed=9)[0]
    a2 = generate(50, 80, seed=9)[0]
    pd.testing.assert_frame_equal(a1, a2)
    t = world["test"].head(200)
    m2 = ResidualModel(0.1).fit(world["train"])
    assert np.allclose(world["m"].predict(t)[0], m2.predict(t)[0])


def test_interval_wider_for_illiquid_and_stale(world):
    t = world["test"]
    p, lo, hi = world["m"].predict(t)
    L, U = world["c"].interval(p, lo, hi)
    w = pd.Series(U - L, index=t.index)
    cnt, ds = t.trade_cnt_60, t.days_since
    assert w[cnt <= cnt.quantile(0.33)].mean() > w[cnt >= cnt.quantile(0.67)].mean()
    assert w[ds >= ds.quantile(0.67)].mean() > w[ds <= ds.quantile(0.33)].mean()


def test_zero_trade_bond_is_valued():
    panel, curve = generate(60, 120, seed=5, shift_size=0.0)
    panel.loc[panel.bond_id == 0, ["traded", "size"]] = 0
    panel.loc[panel.bond_id == 0, "obs_price"] = np.nan
    df = build_features(panel, curve)
    b = df[df.bond_id == 0]
    assert (b.days_since == 999).all() and b.last_dev.isna().all()
    assert np.isfinite(b.baseline).all() and (b.baseline > 0).all()
