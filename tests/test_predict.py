"""
test_inference.py — Unit tests for inference.py

These tests exercise the prediction functions in isolation using
lightweight stubs so they can run without a trained model on disk.
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from unittest.mock import MagicMock, patch
from credit_default_pd.predict import (
    to_dataframe,
    predict,
    RAW_INPUT_COLUMNS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VALID_BORROWER = {
    "RevolvingUtilizationOfUnsecuredLines": 0.766,
    "age": 45,
    "NumberOfTime30-59DaysPastDueNotWorse": 2,
    "DebtRatio": 0.80,
    "MonthlyIncome": 9120.0,
    "NumberOfOpenCreditLinesAndLoans": 13,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 6,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 2.0,
}


# ---------------------------------------------------------------------------
# to_dataframe
# ---------------------------------------------------------------------------

class TestToDataFrame:

    def test_single_borrower_dict(self):
        df = to_dataframe(VALID_BORROWER)
        assert len(df) == 1
        for col in RAW_INPUT_COLUMNS:
            assert col in df.columns

    def test_batch_borrowers_list(self):
        assert len(to_dataframe([VALID_BORROWER, VALID_BORROWER])) == 2

    def test_missing_column_raises(self):
        incomplete = {k: v for k, v in VALID_BORROWER.items() if k != "age"}
        with pytest.raises(ValueError, match="missing required columns"):
            to_dataframe(incomplete)


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------

def _artifacts(pd_value: float = 0.083) -> dict:
    preprocessor = MagicMock()
    preprocessor.transform.return_value = np.zeros((1, 16))
    model = MagicMock()
    model.predict_proba.return_value = np.array([[1 - pd_value, pd_value]])
    calibrator = MagicMock()
    calibrator.predict_proba.return_value = np.array([pd_value])
    return {"model": model, "preprocessor": preprocessor, "calibrator": calibrator}


class TestPredict:

    def test_returns_expected_keys(self):
        result = predict(VALID_BORROWER, _artifacts(0.083))
        assert len(result) == 1
        assert set(result[0]) == {"pd", "status", "model_version", "risk_drivers"}
        assert result[0]["status"] == "APPROVED"

    def test_high_pd_is_declined(self):
        with patch("credit_default_pd.predict.get_risk_drivers", return_value=["x"]):
            result = predict(VALID_BORROWER, _artifacts(0.5))
        assert result[0]["status"] == "DECLINED"
        assert result[0]["risk_drivers"] == ["x"]

    def test_pd_is_clipped_to_0_1(self):
        artifacts = _artifacts(0.5)
        artifacts["calibrator"].predict_proba.return_value = np.array([1.5])
        with patch("credit_default_pd.predict.get_risk_drivers", return_value=[]):
            result = predict(VALID_BORROWER, artifacts)
        assert result[0]["pd"] <= 1.0

    def test_pipeline_components_are_called(self):
        artifacts = _artifacts()
        predict(VALID_BORROWER, artifacts)
        artifacts["preprocessor"].transform.assert_called_once()
        artifacts["model"].predict_proba.assert_called_once()
