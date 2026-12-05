"""End-to-end: generate -> features -> train -> calibrate -> evaluate -> save artifacts."""
import argparse, json, os, pickle, time
import numpy as np
from .data import generate
from .features import build_features
from .model import ResidualModel
from .conformal import CQR, AdaptiveCQR
from .evaluate import summarize, coverage_by_bucket, plot

BURN = 20  # warm-up days (comparable-spread window empty)


def split_trades(df, n_days):
    tr = df[(df.traded == 1) & (df.day >= BURN)]
    a, b = int(0.6 * n_days), int(0.8 * n_days)
    return tr[tr.day < a], tr[(tr.day >= a) & (tr.day < b)], tr[tr.day >= b]


def main(n_bonds=800, n_days=500, seed=42, shift=0.02, alpha=0.1, out="outputs", art="artifacts"):
    t0 = time.time()
    os.makedirs(out, exist_ok=True); os.makedirs(art, exist_ok=True)
    panel, curve = generate(n_bonds, n_days, seed, shift)
    df = build_features(panel, curve)
    train, cal, test = split_trades(df, n_days)
    assert train.day.max() < cal.day.min() and cal.day.max() < test.day.min()  # no future data
    print(f"rows train/cal/test: {len(train)}/{len(cal)}/{len(test)}  ({time.time()-t0:.0f}s)")

    m = ResidualModel(alpha).fit(train)
    pc, lc, hc = m.predict(cal)
    pt, lt, ht = m.predict(test)
    y, yc, day = test.obs_price.values, cal.obs_price.values, test.day.values

    st = CQR(alpha).calibrate(yc, lc, hc)
    Ls, Us = st.interval(pt, lt, ht)
    ad = AdaptiveCQR(alpha).calibrate(yc, lc, hc)
    La, Ua = ad.run(day, y, pt, lt, ht)

    sd = int(0.85 * n_days)
    ok_s, ok_a = (y >= Ls) & (y <= Us), (y >= La) & (y <= Ua)
    res = {
        "baseline_point": summarize(y, test.baseline.values, lt, ht, alpha) | {"coverage": None, "width": None, "pinball": None},
        "model_point": summarize(y, pt, lt, ht, alpha),
        "static_cqr": summarize(y, pt, Ls, Us, alpha),
        "adaptive_cqr": summarize(y, pt, La, Ua, alpha),
        "drift": {"shift_day": sd,
                  "static_pre": float(ok_s[day < sd].mean()), "static_post": float(ok_s[day >= sd].mean()),
                  "adaptive_pre": float(ok_a[day < sd].mean()), "adaptive_post": float(ok_a[day >= sd].mean())},
        "coverage_by_liquidity": coverage_by_bucket(test, Ls, Us),
        "mae_vs_true_price": float(np.mean(np.abs(test.true_price.values - pt))),
    }
    pts = []
    for a in (0.5, 0.3, 0.2, 0.1, 0.05):
        ma = ResidualModel(a).fit(train)
        _, l1, h1 = ma.predict(cal); p2, l2, h2 = ma.predict(test)
        c = CQR(a).calibrate(yc, l1, h1); L, U = c.interval(p2, l2, h2)
        pre = day < sd  # calibration measured on stationary (pre-shift) test days
        pts.append((1 - a, float(np.mean(((y >= L) & (y <= U))[pre]))))
    res["calibration_curve"] = pts
    t1 = time.time(); m.predict(test.head(1000)); res["latency_ms_per_valuation"] = (time.time() - t1) * 1000 / 1000
    res["abstain_rate_5pct_width"] = float(((Us - Ls) / pt > 0.05).mean())
    res["runtime_s"] = time.time() - t0

    plot(pts, day, ok_s, ok_a, sd, f"{out}/calibration.png")
    json.dump(res, open(f"{out}/metrics.json", "w"), indent=2)
    pickle.dump(m, open(f"{art}/model.pkl", "wb"))
    json.dump(ad.state() | {"q_static": st.q}, open(f"{art}/conformal.json", "w"))
    print(json.dumps({k: v for k, v in res.items() if k != "calibration_curve"}, indent=1))
    print("calibration:", [(round(a, 2), round(b, 3)) for a, b in pts])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in dict(n_bonds=800, n_days=500, seed=42, shift=0.02, alpha=0.1).items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    main(**vars(ap.parse_args()))
