"""Synthetic illiquid-bond market generator. True prices are known by construction.

Panel output: one row per (bond, day). `true_price` is the noise-free fair value;
`obs_price` exists only when `traded==1`. `liq_hidden` is ground truth for tests
ONLY and must never be used as a model feature.
"""
import numpy as np
import pandas as pd

RATINGS = ["AAA", "AA", "A", "BBB", "BB"]
BASE_SPREAD = np.array([0.002, 0.004, 0.007, 0.013, 0.025])  # decimal
SECTOR_ADJ = np.array([0.0, 0.0015, 0.003, -0.001, 0.002])
TAU, FREQ, FACE = 2.0, 2, 100.0
DAYS_PER_YEAR = 252


def ns_yield(b0, b1, b2, T):
    """Nelson-Siegel zero rate (decimal). Broadcasts over arrays."""
    T = np.maximum(T, 1e-6)
    x = T / TAU
    f1 = (1 - np.exp(-x)) / x
    return b0 + b1 * f1 + b2 * (f1 - np.exp(-x))


def _ar1(rng, n, mu, phi, sigma, x0=None):
    x = np.empty(n)
    x[0] = mu if x0 is None else x0
    for t in range(1, n):
        x[t] = mu + phi * (x[t - 1] - mu) + sigma * rng.standard_normal()
    return x


def price_bond(coupon, ttm, b0, b1, b2, spread):
    """Vectorised clean-ish price (continuous comp., semiannual coupons).
    All args are 1-D arrays of equal length N. Returns N prices per 100 face."""
    k = np.arange(0, int(np.ceil(ttm.max() * FREQ)) + 1)
    times = ttm[:, None] - k[None, :] / FREQ            # (N, K) time to each CF
    mask = times > 1e-9
    t = np.where(mask, times, 1.0)
    r = ns_yield(b0[:, None], b1[:, None], b2[:, None], t) + spread[:, None]
    df = np.exp(-r * t)
    cf = np.where(mask, coupon[:, None] * FACE / FREQ, 0.0)
    tm = np.maximum(ttm, 1e-6)
    rm = ns_yield(b0, b1, b2, tm) + spread
    return (cf * df).sum(1) + FACE * np.exp(-rm * tm)


def generate(n_bonds=800, n_days=500, seed=42, shift_size=0.01, shift_frac=0.85):
    """Returns (panel, curve). shift_size: spread jump (decimal) applied from
    day int(shift_frac*n_days) -> regime shift in the test window (drift test)."""
    rng = np.random.default_rng(seed)
    # --- curve factors (AR1) ---
    b0 = _ar1(rng, n_days, 0.06, 0.995, 0.0004)
    b1 = _ar1(rng, n_days, -0.015, 0.99, 0.0005)
    b2 = np.full(n_days, 0.005)
    mkt = _ar1(rng, n_days, 0.0, 0.98, 0.0004)
    if shift_size:
        mkt[int(shift_frac * n_days):] += shift_size
    curve = pd.DataFrame({"day": np.arange(n_days), "b0": b0, "b1": b1, "b2": b2, "mkt_spread": mkt})

    # --- bonds ---
    rating = rng.choice(len(RATINGS), n_bonds, p=[.1, .2, .3, .3, .1])
    sector = rng.integers(0, len(SECTOR_ADJ), n_bonds)
    ttm0 = rng.uniform(1, 15, n_bonds) + n_days / DAYS_PER_YEAR  # never matures in window
    coupon = np.round(0.06 + BASE_SPREAD[rating] + rng.normal(0, 0.005, n_bonds), 4).clip(0.01)
    liq = rng.beta(1.2, 3.0, n_bonds)                            # hidden liquidity in (0,1)
    effect = rng.normal(0, 0.0015, n_bonds)                      # hidden bond-specific spread

    # --- panel (bond x day) ---
    B, D = np.repeat(np.arange(n_bonds), n_days), np.tile(np.arange(n_days), n_bonds)
    ttm = ttm0[B] - D / DAYS_PER_YEAR
    spread = (BASE_SPREAD[rating][B] + SECTOR_ADJ[sector][B] + 0.0004 * ttm
              + effect[B] + mkt[D])
    true_p = price_bond(coupon[B], ttm, b0[D], b1[D], b2[D], spread)

    p_trade = 0.02 + 0.6 * liq[B]
    traded = (rng.random(len(B)) < p_trade).astype(int)
    noise_sd = 0.05 + 1.5 * (1 - liq[B]) ** 2                    # price pts, heteroscedastic
    obs = true_p + noise_sd * rng.standard_normal(len(B))
    size = np.where(traded == 1, np.round(rng.lognormal(1.5, 1.0, len(B)) * 1e5, -3), 0.0)

    panel = pd.DataFrame({
        "bond_id": B, "day": D, "rating": rating[B], "sector": sector[B],
        "coupon": coupon[B], "ttm": ttm, "traded": traded,
        "obs_price": np.where(traded == 1, obs, np.nan), "size": size,
        "true_price": true_p, "liq_hidden": liq[B],
    })
    return panel, curve


def time_split(panel, train=0.6, cal=0.2):
    """Strict time-ordered split by day. Returns (train, cal, test) day ranges as frames."""
    n = panel["day"].max() + 1
    a, b = int(train * n), int((train + cal) * n)
    return (panel[panel.day < a], panel[(panel.day >= a) & (panel.day < b)], panel[panel.day >= b])


if __name__ == "__main__":
    p, c = generate()
    print(p.shape, "trade rate:", p.traded.mean().round(3))
    print(p[p.traded == 1].head())
