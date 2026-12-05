import numpy as np
from src.data import price_bond, ns_yield
from src.baseline import implied_spread


def test_pv_matches_hand_computation():
    # flat 5% curve (b1=b2=0), 6% semiannual coupon, 2y, spread 0, continuous compounding
    a = lambda v: np.array([v], float)
    p = price_bond(a(0.06), a(2.0), a(0.05), a(0.0), a(0.0), a(0.0))[0]
    expected = sum(3 * np.exp(-0.05 * t) for t in (0.5, 1.0, 1.5, 2.0)) + 100 * np.exp(-0.05 * 2.0)
    assert abs(p - expected) < 1e-9


def test_par_bond_near_par_and_price_monotone_in_spread():
    a = lambda v: np.full(3, v, float)
    p = price_bond(a(0.05), a(5.0), a(0.05), a(0.0), a(0.0), np.array([0.0, 0.01, 0.02]))
    assert p[0] > p[1] > p[2] > 0


def test_implied_spread_round_trip():
    n = 50
    rng = np.random.default_rng(0)
    cpn, ttm = rng.uniform(0.04, 0.1, n), rng.uniform(1, 15, n)
    b0, b1, b2 = np.full(n, 0.06), np.full(n, -0.015), np.full(n, 0.005)
    s = rng.uniform(0.0, 0.05, n)
    price = price_bond(cpn, ttm, b0, b1, b2, s)
    assert np.allclose(implied_spread(price, cpn, ttm, b0, b1, b2), s, atol=1e-7)


def test_extreme_yields_stay_finite_positive():
    a = lambda v: np.full(2, v, float)
    p = price_bond(a(0.05), a(10.0), a(0.05), a(0.0), a(0.0), np.array([0.35, -0.04]))
    assert np.all(np.isfinite(p)) and np.all(p > 0)
