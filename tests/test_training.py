"""Tests des métriques, de l'entraînement et du Model Registry (alias @champion)."""

import mlflow
import numpy as np
import pytest

from mlops import registry, training
from mlops.metrics import best_threshold, business_cost
from tests.conftest import fake_labeled


def test_business_cost_example():
    # 1 FN (client B) et 1 FP (client C) sur 5 demandes : (10 × 1 + 1 × 1) / 5
    proba = np.array([0.8, 0.3, 0.6, 0.2, 0.4])
    y = np.array([1, 1, 0, 0, 0])
    assert business_cost(y, proba, 0.5) == pytest.approx(2.2)


def test_best_threshold_separates_perfectly():
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    t = best_threshold(y, proba)
    assert 0.3 < t <= 0.7
    assert business_cost(y, proba, t) == 0


def test_dvc_md5_reads_reference_version():
    md5 = training.dvc_md5("data/reference.parquet")
    assert len(md5) == 32
    with pytest.raises(KeyError):
        training.dvc_md5("data/absent.parquet")


def _register(seed: int) -> str:
    train_df, calib_df = fake_labeled(600, seed), fake_labeled(300, seed + 100)
    trained = training.train(train_df, calib_df)
    assert trained.metrics["auc"] > 0.8
    return training.log_and_register(
        trained, train_df, run_name=f"test-{seed}", data_params={"data_version": f"v{seed}"}
    )


def test_register_then_promote_moves_champion_alias(mlflow_local):
    assert registry.get_champion() is None

    v1 = _register(1)
    assert registry.get_champion() is None  # enregistrer ne promeut pas
    registry.set_champion(v1, reason="initial")
    champion = registry.get_champion()
    assert str(champion.version) == v1
    assert 0.05 <= registry.threshold_of(champion) <= 0.95
    assert champion.tags[registry.DATA_VERSION_TAG] == "v1"

    v2 = _register(2)
    assert str(registry.get_champion().version) == v1
    registry.set_champion(v2, reason="meilleur")
    assert str(registry.get_champion().version) == v2
    assert registry.get_champion().tags[registry.REASON_TAG] == "meilleur"


def test_registered_model_reloads_identically(mlflow_local):
    df = fake_labeled(200, 9)
    train_df, calib_df = fake_labeled(600, 3), fake_labeled(300, 4)
    trained = training.train(train_df, calib_df)
    version = training.log_and_register(
        trained, train_df, run_name="reload", data_params={"data_version": "v"}
    )
    loaded = mlflow.sklearn.load_model(registry.model_uri(version))
    X = training.features_matrix(df)
    np.testing.assert_allclose(
        loaded.predict_proba(X)[:, 1], trained.model.predict_proba(X)[:, 1]
    )
