import pytest
from gridos.l5_intel.forecast import evaluate_models
from gridos.l5_intel.regions import REGIONS


def test_xgboost_beats_naive():
    pytest.importorskip("xgboost")
    r = evaluate_models(REGIONS["ME"], ("naive", "xgboost"))
    assert r["xgboost"] < r["naive"]


def test_prophet_runs():
    pytest.importorskip("prophet")
    r = evaluate_models(REGIONS["NP"], ("prophet",), train_days=300, test_days=30)
    assert isinstance(r["prophet"], float) and r["prophet"] < 15


def test_lstm_runs_when_torch_present():
    pytest.importorskip("torch")
    r = evaluate_models(REGIONS["EU"], ("lstm",), train_days=200, test_days=20)
    assert isinstance(r["lstm"], float) and r["lstm"] < 15


def test_unavailable_model_reported_not_hidden():
    r = evaluate_models(REGIONS["IN"], ("lstm",), train_days=60, test_days=10)
    assert isinstance(r["lstm"], (float, str))
