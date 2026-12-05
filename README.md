# Yubi Challenge – Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

Matrix-pricing baseline + LightGBM residual + Conformalized Quantile Regression (CQR) with adaptive (ACI) drift handling. Outputs `price, lower, upper, confidence_flag` per bond.

## Run (one command, about 20 s)

    docker build -t yubi2 . && docker run --rm yubi2

Without Docker (Python 3.11): `make setup && source .venv/bin/activate && make run`

Tests: `make test` (13 tests).
Value bonds on an unseen market: `python -m src.predict --seed 7 --n 10 --mode static` (or `adaptive`).
Out-of-sample stress: `python -m src.run_all --seed 99 --n_bonds 1200 --shift 0.03`

## Execution flow

    generate(seed) -> build_features (past data only) -> time split 60/20/20
      -> LightGBM point + quantile heads on (price - baseline)
      -> CQR calibration (cal set) -> static + adaptive intervals on test
      -> outputs/metrics.json, outputs/calibration.png, artifacts/model.pkl + conformal.json

## Layout
- `src/data.py` synthetic market generator (known true price, heteroscedastic noise, regime shift)
- `src/baseline.py` PV pricing, implied spread, comparable spread
- `src/features.py` leak-free features
- `src/model.py` LightGBM heads; `src/conformal.py` CQR + ACI
- `src/evaluate.py` metrics and plots; `src/run_all.py` pipeline; `src/predict.py` CLI
- `tests/` unit, edge-case and invariant tests

Dependencies are pinned in `requirements.txt`. See `SUBMISSION.md` for the write-up.
