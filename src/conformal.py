"""Conformalized Quantile Regression (CQR) + adaptive (ACI) online alpha update."""
import numpy as np


def cqr_scores(y, lo, hi):
    return np.maximum(lo - y, y - hi)


def conformal_q(scores, alpha):
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


class CQR:
    """Static split-conformal: one correction q from a time-ordered calibration set."""
    def __init__(self, alpha=0.1):
        self.alpha = alpha

    def calibrate(self, y, lo, hi):
        self.scores = cqr_scores(y, lo, hi)
        self.q = conformal_q(self.scores, self.alpha)
        return self

    def interval(self, point, lo, hi):
        return np.minimum(lo - self.q, point), np.maximum(hi + self.q, point)


class AdaptiveCQR:
    """ACI (Gibbs & Candes 2021): alpha_t += gamma*(alpha - err_t), with a rolling score pool.
    Labels for day d are revealed only AFTER day d's intervals are issued."""
    def __init__(self, alpha=0.1, gamma=0.05, window=5000, a_min=0.005, a_max=0.5):
        self.alpha, self.gamma, self.window = alpha, gamma, window
        self.a_min, self.a_max = a_min, a_max

    def calibrate(self, y, lo, hi):
        self.pool = cqr_scores(y, lo, hi)[-self.window:]
        self.alpha_t = self.alpha
        return self

    def run(self, day, y, point, lo, hi):
        order = np.argsort(day, kind="stable")
        L, U = np.empty(len(y)), np.empty(len(y))
        for d in np.unique(day):
            idx = order[day[order] == d]
            q = conformal_q(self.pool, self.alpha_t)
            L[idx], U[idx] = np.minimum(lo[idx] - q, point[idx]), np.maximum(hi[idx] + q, point[idx])
            err = np.mean((y[idx] < L[idx]) | (y[idx] > U[idx]))
            self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.alpha - err), self.a_min, self.a_max))
            self.pool = np.concatenate([self.pool, cqr_scores(y[idx], lo[idx], hi[idx])])[-self.window:]
        return L, U

    def current_q(self):
        return conformal_q(self.pool, self.alpha_t)

    def state(self):
        return {"alpha": self.alpha, "alpha_t": self.alpha_t, "q": self.current_q(),
                "scores": self.pool.tolist()}
