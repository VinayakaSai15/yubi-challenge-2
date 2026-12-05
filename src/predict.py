"""CLI: value bonds on a fresh synthetic market (unseen seed) with saved model + conformal state.
Usage: python -m src.predict --seed 7 --n 10 --mode static|adaptive"""
import argparse, json, pickle
import numpy as np
import pandas as pd
from .data import generate
from .features import build_features


def value(model, q, rows, max_rel_width=0.05):
    p, lo, hi = model.predict(rows)
    lower, upper = np.minimum(lo - q, p), np.maximum(hi + q, p)
    flag = np.where((upper - lower) / p > max_rel_width, "low_confidence_manual_review", "ok")
    return pd.DataFrame({"bond_id": rows.bond_id.values, "rating": rows.rating.values, "price": p,
                         "lower": lower, "upper": upper, "confidence_flag": flag})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n_days", type=int, default=200)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--mode", choices=["static", "adaptive"], default="static")
    ap.add_argument("--art", default="artifacts")
    a = ap.parse_args()
    model = pickle.load(open(f"{a.art}/model.pkl", "rb"))
    st = json.load(open(f"{a.art}/conformal.json"))
    q = st["q_static"] if a.mode == "static" else st["q"]
    panel, curve = generate(400, a.n_days, a.seed, shift_size=0.0)
    df = build_features(panel, curve)
    last = df[df.day == df.day.max()].head(a.n)
    print(value(model, q, last).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
