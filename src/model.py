"""LightGBM residual model: point (L2) + lower/upper quantile heads, all predicting price - baseline."""
import numpy as np
import lightgbm as lgb
from .features import FEATURES, CATEGORICAL

PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42,
              verbose=-1, n_jobs=4, deterministic=True, force_row_wise=True)


class ResidualModel:
    def __init__(self, alpha=0.1):
        self.alpha = alpha

    def fit(self, df):
        X, y = df[FEATURES], df["resid"]
        kw = dict(categorical_feature=CATEGORICAL)
        self.point = lgb.LGBMRegressor(objective="l2", **PARAMS).fit(X, y, **kw)
        self.lo = lgb.LGBMRegressor(objective="quantile", alpha=self.alpha / 2, **PARAMS).fit(X, y, **kw)
        self.hi = lgb.LGBMRegressor(objective="quantile", alpha=1 - self.alpha / 2, **PARAMS).fit(X, y, **kw)
        return self

    def predict(self, df):
        """Returns (point, lo, hi) prices. Enforces lo <= point <= hi (no quantile crossing)."""
        X, base = df[FEATURES], df["baseline"].values
        p = base + self.point.predict(X)
        a, b = base + self.lo.predict(X), base + self.hi.predict(X)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        return p, np.minimum(lo, p), np.maximum(hi, p)
