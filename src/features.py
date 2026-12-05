"""Leak-free feature builder. Every feature at day d uses information from days < d only."""
import numpy as np
import pandas as pd
from .baseline import price_chunked, implied_spread, comparable_spread, modified_duration

FEATURES = ["rating", "sector", "coupon", "ttm", "duration", "comp_spread", "days_since",
            "last_dev", "last_gap", "last_size", "trade_cnt_60", "b0", "b1"]
CATEGORICAL = ["rating", "sector"]


def build_features(panel: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["bond_id", "day"]).reset_index(drop=True)
    day = df.day.values
    b0, b1, b2 = (curve[c].values[day] for c in ("b0", "b1", "b2"))
    cpn, ttm = df.coupon.values, df.ttm.values
    tr = df.traded.values == 1

    implied = np.full(len(df), np.nan)
    implied[tr] = implied_spread(df.obs_price.values[tr], cpn[tr], ttm[tr], b0[tr], b1[tr], b2[tr])
    comp = comparable_spread(day, df.rating.values, df.sector.values, ttm, df.traded.values, implied)

    df["b0"], df["b1"] = b0, b1
    df["comp_spread"] = comp
    df["baseline"] = price_chunked(cpn, ttm, b0, b1, b2, comp)
    df["duration"] = modified_duration(cpn, ttm, b0, b1, b2, comp)
    df["resid"] = df.obs_price - df.baseline          # ML target (NaN when no trade)

    # own trade history, strictly past: shift(1) then forward-fill within bond
    tmp = pd.DataFrame({
        "bond_id": df.bond_id,
        "dev": implied - comp,
        "price": df.obs_price,
        "size": np.where(tr, df["size"], np.nan),
        "lday": np.where(tr, day, np.nan),
    })
    last = tmp.groupby("bond_id")[["dev", "price", "size", "lday"]].shift(1)
    last = last.groupby(tmp.bond_id).ffill()
    df["last_dev"] = last.dev
    df["last_gap"] = last.price - df.baseline
    df["last_size"] = last["size"]
    df["days_since"] = np.where(last.lday.isna(), 999, day - last.lday)

    c = df.groupby("bond_id").traded.cumsum()
    g = c.groupby(df.bond_id)
    df["trade_cnt_60"] = g.shift(1).fillna(0) - g.shift(61).fillna(0)
    return df
