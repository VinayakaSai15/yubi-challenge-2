import pytest
from src.run_all import main


@pytest.fixture(scope="module")
def res(tmp_path_factory):
    d = tmp_path_factory.mktemp("o")
    return main(out=str(d / "o"), art=str(d / "a"))


def test_static_coverage_meets_target_when_stationary(res):
    assert res["drift"]["static_pre"] >= 0.88          # 90% target - tolerance


def test_shift_breaks_static_but_adaptive_recovers(res):
    d = res["drift"]
    assert d["static_post"] < 0.85                      # drift degrades static CQR
    assert d["adaptive_post"] > d["static_post"] + 0.05
    assert d["adaptive_post"] >= 0.85                   # adaptive recovers


def test_model_beats_baseline_and_calibration_curve_monotone(res):
    assert res["model_point"]["mae"] < res["baseline_point"]["mae"]
    emp = [e for _, e in res["calibration_curve"]]
    assert emp == sorted(emp)
    assert all(e >= n - 0.05 for n, e in res["calibration_curve"])
