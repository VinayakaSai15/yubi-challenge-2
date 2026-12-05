"""Matrix-pricing baseline: benchmark curve + comparable-bond spread (past data only)."""
import numpy as np
from .data import price_bond

CH = 50_000


def price_chunked(coupon, ttm, b0, b1, b2, spread):
    out = np.empty(len(coupon))
    for i in range(0, len(coupon), CH):
        s = slice(i, i + CH)
        out[s] = price_bond(coupon[s], ttm[s], b0[s], b1[s], b2[s], spread[s])
    return out


def implied_spread(price, coupon, ttm, b0, b1, b2, lo=-0.05, hi=0.40, iters=32):
    """Vectorised bisection: spread s.t. PV(curve+spread) == price. Price is decreasing in spread."""
    lo = np.full(len(price), lo)
    hi = np.full(len(price), hi)
    for _ in range(iters):
        mid = (lo + hi) / 2
        too_high = price_chunked(coupon, ttm, b0, b1, b2, mid) > price
        lo = np.where(too_high, mid, lo)
        hi = np.where(too_high, hi, mid)
    return (lo + hi) / 2


def comparable_spread(day, rating, sector, ttm, traded, implied, window=20, min_n=5, prior=0.01):
    """Mean implied spread of comparable trades in days [d-window, d-1] (strictly past).
    Fallback chain: (rating,sector,tenor) -> (rating,tenor) -> all -> prior."""
    D = int(day.max()) + 1
    tr = traded == 1
    bucket = np.digitize(ttm, [5, 10])
    levels = [(rating * 15 + sector * 3 + bucket, 75, min_n),
              (rating * 3 + bucket, 15, min_n),
              (np.zeros(len(day), int), 1, 1)]
    comp = np.full(len(day), np.nan)
    lo = np.maximum(day - window, 0)
    for gid, G, mn in levels:
        S, C = np.zeros((G, D)), np.zeros((G, D))
        np.add.at(S, (gid[tr], day[tr]), implied[tr])
        np.add.at(C, (gid[tr], day[tr]), 1.0)
        cs = np.concatenate([np.zeros((G, 1)), S.cumsum(1)], 1)  # cs[:,j] = sum over days < j
        cc = np.concatenate([np.zeros((G, 1)), C.cumsum(1)], 1)
        s, c = cs[gid, day] - cs[gid, lo], cc[gid, day] - cc[gid, lo]
        ok = np.isnan(comp) & (c >= mn)
        comp[ok] = s[ok] / c[ok]
    comp[np.isnan(comp)] = prior
    return comp


def modified_duration(coupon, ttm, b0, b1, b2, spread, bump=1e-4):
    up = price_chunked(coupon, ttm, b0, b1, b2, spread + bump)
    dn = price_chunked(coupon, ttm, b0, b1, b2, spread - bump)
    mid = price_chunked(coupon, ttm, b0, b1, b2, spread)
    return (dn - up) / (2 * bump * mid)
