"""Tests de la règle de déclenchement et du challenger."""

from dataclasses import replace

import pytest

from mlops import data, registry, retraining
from mlops.config import Paths
from mlops.data import BATCH_COL, ID_COL, TARGET_COL
from mlops.drift import DriftResult
from tests.conftest import fake_labeled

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


def test_trigger_reports_degradation():
    decision = retraining.should_retrain(DRIFT, {"auc": 0.74, "business_cost": 0.60}, BASELINE)
    assert decision.auc_drop == pytest.approx(0.02)
    assert decision.cost_increase == pytest.approx(0.08)
    assert "AUC" in decision.reason and "coût" in decision.reason


@pytest.fixture
def scenario_files(tmp_path, monkeypatch):
    """Référence et 3 lots factices écrits sur disque, comme ceux de ``mlops.data``."""
    paths = Paths(data=tmp_path)
    paths.batches.mkdir()
    fake_labeled(800, 0).to_parquet(paths.reference, index=False)
    for k in (1, 2, 3):
        batch = fake_labeled(400, k)
        batch.insert(1, BATCH_COL, k)
        batch.drop(columns=[TARGET_COL]).to_parquet(paths.batch_features(k), index=False)
        batch[[ID_COL, TARGET_COL]].to_parquet(paths.batch_labels(k), index=False)
    for module in (data, retraining):
        monkeypatch.setattr(module, "settings", replace(module.settings, paths=paths))
    return paths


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
