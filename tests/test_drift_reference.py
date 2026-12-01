"""La référence de dérive suit le champion : promotion, retour arrière, cache DVC."""

import shutil
from dataclasses import replace

import pytest

from mlops import drift, drift_reference, promotion, registry, training
from mlops.drift import SCORE_COL
from tests.conftest import fake_labeled
from tests.test_promotion import _challenger


def _initial_champion() -> str:
    train_df, calib_df = fake_labeled(600, 1), fake_labeled(300, 2)
    trained = training.train(train_df, calib_df)
    version = training.log_and_register(
        trained, train_df, run_name="initial", data_params={"data_version": "v1"}
    )
    drift_reference.save(drift.drift_reference(trained.model, calib_df), version)
    registry.set_champion(version, reason="initial")
    return version


def _tag(version: str) -> str:
    mv = registry.client().get_model_version(registry.settings.model_name, version)
    return mv.tags[drift_reference.TAG]


def test_reference_follows_promotion_and_rollback(mlflow_local):
    path = mlflow_local.paths.drift_reference
    v1 = _initial_champion()
    assert drift_reference.file_md5(path) == _tag(v1)
    ref1 = drift_reference.load(registry.get_champion())
    assert len(ref1) == 300 and SCORE_COL in ref1

    challenger = _challenger(informative=True)
    decision = promotion.decide(challenger, registry.get_champion())
    promotion.apply(replace(decision, promote=True), challenger, cycle="lot 4")

    # Nouvelle référence : le jeu de test commun, noté par le nouveau champion.
    v2 = challenger.version
    assert drift_reference.file_md5(path) == _tag(v2) != _tag(v1)
    ref2 = drift_reference.load(registry.get_champion())
    assert len(ref2) == len(challenger.data.test)
    expected = challenger.trained.model.predict_proba(
        training.features_matrix(challenger.data.test)
    )[:, 1]
    assert ref2[SCORE_COL].to_numpy() == pytest.approx(expected)
    # L'ancienne référence reste disponible dans le cache.
    v1_version = registry.client().get_model_version(mlflow_local.model_name, v1)
    assert drift_reference.load(v1_version).equals(ref1)

    promotion.rollback("incident")
    assert drift_reference.file_md5(path) == _tag(v1)


def test_rejected_challenger_keeps_reference(mlflow_local):
    v1 = _initial_champion()
    challenger = _challenger(informative=False)
    decision = promotion.decide(challenger, registry.get_champion())
    promotion.apply(decision, challenger, cycle="lot 4")
    assert not decision.promote
    assert drift_reference.file_md5(mlflow_local.paths.drift_reference) == _tag(v1)


def test_missing_reference_is_explicit(mlflow_local):
    v1 = _initial_champion()
    champion = registry.get_champion()
    mlflow_local.paths.drift_reference.unlink()
    shutil.rmtree(drift_reference.DVC_CACHE)
    with pytest.raises(LookupError, match="dvc pull"):
        drift_reference.load(champion)
    registry.client().delete_model_version_tag(mlflow_local.model_name, v1, drift_reference.TAG)
    with pytest.raises(LookupError, match="pas de référence"):
        drift_reference.load(registry.get_champion())
