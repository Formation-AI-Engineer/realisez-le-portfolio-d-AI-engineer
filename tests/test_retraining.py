"""Tests de la règle de déclenchement et du challenger."""

from dataclasses import replace

import pytest

from mlops import registry, retraining
from mlops.data import BATCH_COL, ID_COL
from mlops.drift import DriftResult

BASELINE = {"auc": 0.76, "business_cost": 0.52}
DRIFT = DriftResult(score_p_value=1e-10)
NO_DRIFT = DriftResult(score_p_value=0.5)


@pytest.mark.parametrize(
    ("drift", "perf", "retrain"),
    [
        (NO_DRIFT, {"auc": 0.70, "business_cost": 0.80}, False),  # dégradé mais pas de dérive
        (DRIFT, {"auc": 0.755, "business_cost": 0.53}, False),  # dérive sans conséquence
        (DRIFT, {"auc": 0.74, "business_cost": 0.53}, True),  # baisse d'AUC
        (DRIFT, {"auc": 0.755, "business_cost": 0.60}, True),  # hausse du coût
    ],
)
def test_trigger_rule(drift, perf, retrain):
    decision = retraining.should_retrain(drift, perf, BASELINE)
    assert decision.retrain is retrain
    assert decision.reason


@pytest.mark.parametrize(
    ("perf", "retrain"),
    [
        ({"auc": 0.747, "business_cost": 0.52}, False),  # baisse d'AUC = seuil (0,013)
        ({"auc": 0.746, "business_cost": 0.52}, True),  # juste au-delà
        ({"auc": 0.76, "business_cost": 0.555}, False),  # hausse du coût = seuil (0,035)
        ({"auc": 0.76, "business_cost": 0.556}, True),
    ],
)
def test_trigger_thresholds_are_strict(perf, retrain, monkeypatch):
    """« Au-delà du seuil » : un écart égal au seuil ne déclenche pas (malgré les flottants)."""
    s = replace(retraining.settings, max_auc_drop=0.013, max_cost_increase=0.035)
    monkeypatch.setattr(retraining, "settings", s)
    assert retraining.should_retrain(DRIFT, perf, BASELINE).retrain is retrain


@pytest.mark.parametrize(("p", "drift"), [(0.049, True), (0.05, False), (0.2, False)])
def test_score_drift_threshold(p, drift):
    """Dérive du score si p < 0,05 (strictement)."""
    assert DriftResult(score_p_value=p).score_drift is drift
    decision = retraining.should_retrain(
        DriftResult(score_p_value=p), {"auc": 0.60, "business_cost": 0.90}, BASELINE
    )
    assert decision.retrain is drift  # forte dégradation : seule la dérive décide


def test_trigger_reports_degradation():
    decision = retraining.should_retrain(DRIFT, {"auc": 0.74, "business_cost": 0.60}, BASELINE)
    assert decision.auc_drop == pytest.approx(0.02)
    assert decision.cost_increase == pytest.approx(0.08)
    assert "AUC" in decision.reason and "coût" in decision.reason


def test_challenger_data_respects_label_delay(scenario_files):
    d = retraining.challenger_data(current_batch=3)
    assert d.batches == [1, 2]
    ids = {name: set(df[ID_COL]) for name, df in [("train", d.train), ("calib", d.calib),
                                                  ("test", d.test)]}
    # Jeu de test : uniquement le dernier lot labellisé, jamais vu à l'entraînement.
    assert set(d.test[BATCH_COL]) == {2}
    assert not ids["test"] & (ids["train"] | ids["calib"])
    assert not ids["train"] & ids["calib"]
    # Le lot 3 n'a pas encore ses labels.
    assert not d.train[BATCH_COL].eq(3).any()
    # Tout est utilisé : référence + lot 1 + lot 2.
    assert len(d.train) + len(d.calib) + len(d.test) == 800 + 2 * 400


def test_challenger_data_needs_labels(scenario_files):
    with pytest.raises(ValueError):
        retraining.challenger_data(current_batch=1)
    assert retraining.challenger_data(current_batch=2).batches == [1]


def test_train_challenger_registers_without_promoting(mlflow_local, scenario_files, monkeypatch):
    monkeypatch.setattr(retraining, "settings", replace(mlflow_local, paths=scenario_files))
    challenger = retraining.train_challenger(current_batch=3)
    assert registry.get_champion() is None  # enregistré, pas promu
    version = registry.client().get_model_version(mlflow_local.model_name, challenger.version)
    assert version.tags[registry.DATA_VERSION_TAG].count("+") == 1
    baseline = registry.baseline_of(version)
    assert baseline["auc"] == pytest.approx(challenger.trained.metrics["auc"])


def test_baseline_falls_back_on_run_metrics(mlflow_local):
    from tests.test_training import _register

    version = _register(1)
    c = registry.client()
    for tag in (registry.BASELINE_AUC_TAG, registry.BASELINE_COST_TAG):
        c.delete_model_version_tag(mlflow_local.model_name, version, tag)
    mv = c.get_model_version(mlflow_local.model_name, version)
    metrics = c.get_run(mv.run_id).data.metrics
    assert registry.baseline_of(mv) == {"auc": metrics["auc"],
                                        "business_cost": metrics["business_cost"]}
