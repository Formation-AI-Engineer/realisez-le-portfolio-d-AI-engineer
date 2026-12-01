"""Tests de la mesure de dérive (Evidently) et de performance par lot."""

import numpy as np
import pytest

from mlops.data import FEATURES, TARGET_COL, inject_drift
from mlops.drift import SCORE_COL, drift_reference, measure_drift, measure_performance
from mlops.training import fit
from tests.conftest import fake_labeled


@pytest.fixture(scope="module")
def model_and_reference():
    model = fit(fake_labeled(1500, 1))
    return model, drift_reference(model, fake_labeled(2000, 2))


def _scored(model, df):
    cur = df[FEATURES].astype("float64")
    cur[SCORE_COL] = model.predict_proba(cur)[:, 1]
    return cur


def test_no_drift_on_same_distribution(model_and_reference):
    model, reference = model_and_reference
    result = measure_drift(reference, _scored(model, fake_labeled(2000, 3)))
    assert not result.score_drift
    assert result.drifted_features == []
    assert set(result.feature_distances) == set(FEATURES)


def test_drift_detected_on_score_and_culprit_features(model_and_reference, tmp_path):
    model, reference = model_and_reference
    drifted = inject_drift(fake_labeled(2000, 3), intensity=1.0)
    html = tmp_path / "rapport.html"
    result = measure_drift(reference, _scored(model, drifted), html_path=html)
    assert result.score_drift
    assert result.drifted_features[:2] in (
        ["EXT_SOURCE_2", "EXT_SOURCE_3"],
        ["EXT_SOURCE_3", "EXT_SOURCE_2"],
    )
    assert "CREDIT_TERM" not in result.drifted_features  # les ratios ne bougent pas
    assert 0 < result.drift_share < 1
    assert html.stat().st_size > 0


def test_measure_performance():
    df = fake_labeled(1000, 4)
    model = fit(fake_labeled(1500, 1))
    proba = model.predict_proba(df[FEATURES].astype("float64"))[:, 1]
    perf = measure_performance(df[TARGET_COL].to_numpy(), proba, 0.5)
    assert perf["auc"] > 0.8
    assert perf["n"] == 1000
    assert perf["refusal_rate"] == pytest.approx(np.mean(proba >= 0.5))
    assert perf["default_rate"] == pytest.approx(df[TARGET_COL].mean())
