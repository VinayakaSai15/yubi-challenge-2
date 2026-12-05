import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pinball(y, q, tau):
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def summarize(y, point, lo, hi, alpha):
    return {"mae": float(np.mean(np.abs(y - point))), "rmse": float(np.sqrt(np.mean((y - point) ** 2))),
            "coverage": float(np.mean((y >= lo) & (y <= hi))), "width": float(np.mean(hi - lo)),
            "pinball": pinball(y, lo, alpha / 2) + pinball(y, hi, 1 - alpha / 2)}


def coverage_by_bucket(df, lo, hi, col="trade_cnt_60", n=3):
    b = pd.qcut(df[col].rank(method="first"), n, labels=["illiquid", "mid", "liquid"][:n])
    ok = ((df.obs_price.values >= lo) & (df.obs_price.values <= hi)).astype(float)
    t = pd.DataFrame({"b": b.values, "ok": ok, "w": hi - lo}).groupby("b", observed=True).mean()
    return {k: {"coverage": float(v.ok), "width": float(v.w)} for k, v in t.iterrows()}


def plot(curve_pts, day, ok_static, ok_adapt, shift_day, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    nom, emp = zip(*curve_pts)
    ax[0].plot([0, 1], [0, 1], "k--", label="ideal")
    ax[0].plot(nom, emp, "o-", label="CQR")
    ax[0].set(xlabel="nominal coverage", ylabel="empirical coverage", title="Calibration curve (test)")
    ax[0].legend()
    for ok, name in ((ok_static, "static CQR"), (ok_adapt, "adaptive CQR")):
        s = pd.Series(ok).groupby(day).mean().rolling(10, min_periods=3).mean()
        ax[1].plot(s.index, s.values, label=name)
    ax[1].axvline(shift_day, color="r", ls=":", label="regime shift")
    ax[1].axhline(0.9, color="k", ls="--", lw=0.8)
    ax[1].set(xlabel="day", ylabel="rolling coverage", title="Coverage under drift")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
