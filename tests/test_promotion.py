"""Tests de la comparaison champion/challenger, de la promotion et du retour arrière."""

from dataclasses import replace

import numpy as np
import pytest

from mlops import promotion, registry, training
from mlops.data import TARGET_COL
from mlops.retraining import Challenger, ChallengerData
from tests.conftest import fake_labeled

CHAMPION = {"auc": 0.75, "business_cost": 0.60}


@pytest.mark.parametrize(
    ("challenger", "promote", "word"),
    [
        ({"auc": 0.76, "business_cost": 0.55}, True, "baisse"),
        ({"auc": 0.747, "business_cost": 0.55}, True, "baisse"),  # écart d'AUC toléré
        ({"auc": 0.70, "business_cost": 0.55}, False, "AUC"),  # AUC dégradée
        ({"auc": 0.80, "business_cost": 0.60}, False, "coût"),  # coût identique
    ],
)
def test_promotion_rule(challenger, promote, word):
    decided, reason = promotion.compare(CHAMPION, challenger)
    assert decided is promote
    assert word in reason


@pytest.mark.parametrize(
    ("challenger", "promote"),
    [
        ({"auc": 0.745, "business_cost": 0.55}, True),  # AUC = champion − tolérance : accepté
        ({"auc": 0.744, "business_cost": 0.55}, False),  # juste en dessous
        ({"auc": 0.80, "business_cost": 0.5999}, True),  # coût à peine plus bas : promu
    ],
)
def test_promotion_rule_boundaries(challenger, promote, monkeypatch):
    monkeypatch.setattr(promotion, "settings", replace(promotion.settings, auc_tolerance=0.005))
    assert promotion.compare(CHAMPION, challenger)[0] is promote


def _champion() -> str:
    train_df, calib_df = fake_labeled(600, 1), fake_labeled(300, 2)
    version = training.log_and_register(
        training.train(train_df, calib_df), train_df, run_name="champion",
        data_params={"data_version": "v1"},
    )
    registry.set_champion(version, reason="initial")
    return version


def _challenger(informative: bool) -> Challenger:
    """Challenger entraîné sur des labels réels (meilleur) ou mélangés au hasard (pire)."""
    train_df, calib_df = fake_labeled(600, 3), fake_labeled(300, 4)
    if not informative:
        rng = np.random.default_rng(0)
        train_df[TARGET_COL] = rng.permutation(train_df[TARGET_COL].to_numpy())
    trained = training.train(train_df, calib_df)
    version = training.log_and_register(
        trained, train_df, run_name="challenger", data_params={"data_version": "v2"}
    )
    data = ChallengerData(train_df, calib_df, fake_labeled(400, 5), batches=[1, 2])
    return Challenger(version, trained, data)


def test_better_challenger_is_promoted(mlflow_local):
    # Champion un peu moins bon : entraîné sur peu de données.
    weak = training.train(fake_labeled(60, 7), fake_labeled(300, 8))
    v_weak = training.log_and_register(
        weak, fake_labeled(60, 7), run_name="faible", data_params={"data_version": "v0"}
    )
    registry.set_champion(v_weak, reason="champion faible")
    challenger = _challenger(informative=True)

    decision = promotion.decide(challenger, registry.get_champion())
    assert decision.promote, decision.reason
    promotion.apply(decision, challenger, cycle="lot 4")

    champion = registry.get_champion()
    assert str(champion.version) == challenger.version
    assert champion.tags[registry.DECISION_TAG] == "promu"
    assert champion.tags[registry.COMPARED_WITH_TAG] == v_weak
    assert "lot 4" in champion.tags[registry.REASON_TAG]
    # Nouvelle performance de base : celle mesurée sur le jeu de test commun.
    assert registry.baseline_of(champion) == pytest.approx(decision.challenger)


def test_worse_challenger_is_rejected(mlflow_local):
    v1 = _champion()
    challenger = _challenger(informative=False)

    decision = promotion.decide(challenger, registry.get_champion())
    assert not decision.promote
    promotion.apply(decision, challenger, cycle="lot 4")

    assert str(registry.get_champion().version) == v1  # champion conservé
    rejected = registry.client().get_model_version(mlflow_local.model_name, challenger.version)
    assert rejected.tags[registry.DECISION_TAG] == "refusé"
    assert rejected.tags[registry.DECISION_REASON_TAG] == decision.reason
    run = registry.client().get_run(rejected.run_id)
    assert run.data.metrics["test_champion_auc"] == pytest.approx(decision.champion["auc"])


def test_rollback_restores_previous_champion(mlflow_local):
    with pytest.raises(LookupError):
        promotion.rollback()  # pas de champion
    v1 = _champion()
    with pytest.raises(LookupError):
        promotion.rollback()  # le modèle initial n'a remplacé personne

    challenger = _challenger(informative=True)
    decision = promotion.decide(challenger, registry.get_champion())
    promotion.apply(replace(decision, promote=True), challenger, cycle="lot 4")
    assert str(registry.get_champion().version) == challenger.version

    assert promotion.rollback("incident") == v1
    assert str(registry.get_champion().version) == v1
    removed = registry.client().get_model_version(mlflow_local.model_name, challenger.version)
    assert removed.tags[registry.DECISION_TAG] == "retirée"


def test_successive_rollbacks_walk_back_the_chain(mlflow_local):
    """v1 → v2 → v3 promues ; deux retours arrière ramènent v2 puis v1, pas plus loin."""
    v1 = _champion()
    versions = [v1]
    for cycle in ("lot 4", "lot 5"):
        challenger = _challenger(informative=True)
        decision = promotion.decide(challenger, registry.get_champion())
        promotion.apply(replace(decision, promote=True), challenger, cycle=cycle)
        versions.append(challenger.version)
    v1, v2, v3 = versions
    assert str(registry.get_champion().version) == v3

    assert promotion.rollback() == v2
    assert promotion.rollback() == v1
    with pytest.raises(LookupError):
        promotion.rollback()  # v1 est le modèle initial
    tags = {v: registry.client().get_model_version(mlflow_local.model_name, v).tags
            for v in (v2, v3)}
    assert tags[v2][registry.DECISION_TAG] == tags[v3][registry.DECISION_TAG] == "retirée"


def test_notify_api_is_best_effort(mlflow_local, monkeypatch):
    monkeypatch.setattr(
        promotion, "settings", replace(mlflow_local, api_url="http://127.0.0.1:9")
    )
    assert promotion.notify_api() is None  # API absente : pas d'exception


def test_notify_api_sends_admin_token(mlflow_local, monkeypatch):
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b'{"previous_version": "1", "version": "2", "reloaded": true}'

    def fake_urlopen(request, timeout):
        seen["url"], seen["token"] = request.full_url, request.get_header("X-admin-token")
        return Response()

    monkeypatch.setattr(promotion.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        promotion, "settings", replace(mlflow_local, api_url="http://api/", admin_token="s")
    )
    assert promotion.notify_api()["reloaded"] is True
    assert seen == {"url": "http://api/admin/reload", "token": "s"}
