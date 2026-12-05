# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Vinayaka Sai Bommali
**Institution & Roll Identifier:** VIT-AP | 23BCE20143
**GitHub Repository Link:** https://github.com/VinayakaSai15/yubi-challenge-2
**Target Commit Hash:** 35e3b20a6734a250a0fae8610cb7229a950a10c5

## 1. Problem Definition
Rarely traded bonds have no reliable market price. The system must output a point valuation plus an interval with a distribution-free guarantee P(price ∈ [L,U]) ≥ 1−α, widen with staleness and illiquidity, stay valid under regime change, and abstain when uncertainty is too large.

## 2. Solution Approach
**User flow**
1. Provide bond terms (coupon, maturity, rating, sector), trade history and the benchmark curve.
2. System computes a curve-based fair value using comparable-bond spreads.
3. An ML model corrects the baseline.
4. Output: `price, lower, upper, confidence_flag` (`low_confidence_manual_review` when width > 5% of price).

**Trade-offs**
- Baseline + residual ML, not end-to-end ML: interpretable, works with zero trades.
- Conformal, not parametric/Bayesian intervals: distribution-free, at the cost of wider intervals.
- Synthetic, not real data: reproducible in under 3 minutes with known ground truth, at the cost of external validity.

## 3. User Interface
CLI (`python -m src.predict`) plus `outputs/metrics.json` and `outputs/calibration.png`. No GUI.

## 4. System Architecture & Technical Approach
**Formulation.** P = B(c, y(t)+s_comp) + f(x). B is the present value of cash flows on a Nelson-Siegel curve plus spread (continuous compounding). s_comp is the mean implied spread (vectorised bisection solve) of comparable trades over the previous 20 days, with fallback chain rating×sector×tenor → rating×tenor → market → prior. f is LightGBM on 13 features (staleness, last-trade deviation, trade count, duration, curve level/slope).

**Intervals.** LightGBM quantile heads at α/2 and 1−α/2, corrected by Conformalized Quantile Regression: q = the ⌈(n+1)(1−α)⌉/n quantile of s_i = max(lo_i−y_i, y_i−hi_i) on a time-ordered calibration set. Drift is handled by Adaptive Conformal Inference: α_{t+1} = α_t + γ(α − err_t), γ=0.05, rolling 5,000-score pool, labels revealed only after each day's intervals are issued.

**Why these choices.** Vectorised NumPy prices 400k bond-days in about 1 s; LightGBM offers native quantile loss and NaN handling; conformal calibration is model-agnostic.

## 5. Invariants, Concurrency & Edge Conditions
**Invariants (all tested)**
- lower ≤ point ≤ upper and price > 0.
- Features at day d use days < d only: a test rebuilds features on truncated history and asserts identical values.
- Strictly time-ordered train/calibration/test split.
- Fixed seeds: identical results across runs.
- Baseline PV equals a hand-computed PV (1e-9); implied-spread round trip within 1e-7.
- Coverage ≥ 0.88 at the 90% target on stationary data.
- Intervals are wider for illiquid and stale bonds.

**Edge cases.** Never-traded bond; extreme spreads (+35%, −4%); a +200 bp regime shift where static coverage must fail and adaptive must recover.

## 6. Empirical Benchmarks
**Environment.** macOS, Python 3.11, LightGBM 4.5.0, seed 42, 800 bonds × 500 days (76k trades), 60/20/20 time split, 15,228 test trades, α=0.1, spread shift +2% at day 425. Data are synthetic, so results validate the method, not real-market accuracy.

- MAE 1.92 (baseline) → 1.54 (model), −20%. RMSE 3.43 → 2.91, −15%. MAE against the noise-free true price: 1.35.
- Coverage before the shift: static 0.929. After the shift: static 0.767, adaptive 0.910 (adaptive before the shift: 0.894).
- Mean width: static 3.45, adaptive 8.81 price points.
- Static coverage / width by liquidity (full test including the shift): illiquid 0.798 / 4.67, mid 0.807 / 3.29, liquid 0.815 / 2.39.
- Calibration before the shift, nominal → empirical: 0.5→0.586, 0.7→0.772, 0.8→0.866, 0.9→0.929, 0.95→0.964.
- Latency: 0.014 ms per valuation (batch of 1,000, excluding feature build). Full pipeline: 18 s.
- Abstain rate: 17.8% at the 5% width threshold.

## 7. Trade-Off Analysis & Scalability Limits
- Conformal coverage is marginal, not conditional: per-bucket coverage is uneven (illiquid 0.80 under shift). Remedy: Mondrian conformal per liquidity bucket.
- Adaptive coverage costs about 2.5× wider intervals.
- At 10× scale (4M bond-days) the panel needs about 0.7 GB and the 32-pass bisection solver dominates (replace with Newton using analytic duration, about 5 passes). Move feature building to Polars/DuckDB with incremental daily features and serve from precomputed per-bond state. The ACI loop is O(days).

## 8. AI Assistance Audit Log
**Tools:** Claude (claude.ai chat) for code generation and design review.

**Flaw 1.** The first calibration curve was computed over the whole test window, including the regime shift. Correctly calibrated intervals looked under-covered (0.9 nominal → about 0.80). Diagnosis: rolling coverage showed 0.93 before day 425 and a sharp drop after, so exchangeability was violated, not the method. Fix: the calibration curve now uses pre-shift test days only, and the shift is evaluated separately with static vs adaptive.

**Flaw 2.** Generated pricing code contained a dead placeholder expression; caught in review and removed.
