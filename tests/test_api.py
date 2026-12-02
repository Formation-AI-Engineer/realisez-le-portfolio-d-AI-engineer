"""Tests de l'API : chargement par alias, prédiction, rechargement à chaud, jeton admin."""

from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.model_service import ChampionService
from app.schemas import ClientFeatures
from mlops import registry, training
from mlops.data import DOMAIN_FEATURES, FEATURES, ID_COL, add_domain_features
from tests.conftest import fake_labeled

RAW_INPUTS = [f for f in FEATURES if f not in DOMAIN_FEATURES]


def _register_champion(seed: int) -> tuple[str, training.TrainedModel]:
    train_df, calib_df = fake_labeled(600, seed), fake_labeled(300, seed + 100)
    trained = training.train(train_df, calib_df)
    version = training.log_and_register(
        trained, train_df, run_name=f"api-{seed}", data_params={"data_version": f"v{seed}"}
    )
    registry.set_champion(version, reason="test")
    return version, trained


def _payload(df) -> list[dict]:
    """Demandes au format JSON : colonnes brutes seulement, NaN -> null."""
    rows = df[[ID_COL, *RAW_INPUTS]].astype(object).where(df.notna(), None)
    return rows.to_dict(orient="records")


@pytest.fixture
def api(mlflow_local, monkeypatch):
    monkeypatch.setattr(app_main, "service", ChampionService())

    def start() -> TestClient:
        return TestClient(app_main.app)

    return start


def test_schema_covers_raw_features():
    fields = set(ClientFeatures.model_fields) - {ID_COL, "batch"}
    assert fields == set(RAW_INPUTS)


def test_without_champion_api_starts_but_refuses(api):
    with api() as client:
        assert client.get("/health").json() == {"status": "no_model", "model_version": None}
        assert client.post("/predict", json={"EXT_SOURCE_2": 0.5}).status_code == 503
        assert client.post("/admin/reload").status_code == 503


def test_predict_uses_champion_and_its_threshold(api):
    version, trained = _register_champion(1)
    df = fake_labeled(50, 7)
    expected = trained.model.predict_proba(
        training.features_matrix(add_domain_features(df))
    )[:, 1]

    with api() as client:
        info = client.get("/model/info").json()
        assert info["version"] == version
        assert info["threshold"] == trained.threshold
        assert info["data_version"] == "v1"

        # Une demande : les ratios sont recalculés par l'API (ceux envoyés sont ignorés).
        one = {**_payload(df.head(1))[0], "CREDIT_TERM": 999.0}
        r = client.post("/predict", json=one).json()
        assert r["probability"] == pytest.approx(expected[0], abs=1e-6)
        assert r["decision"] == ("refusé" if expected[0] >= trained.threshold else "accordé")
        assert r["model_version"] == version

        # Un lot : mêmes probabilités qu'à l'entraînement (pas d'écart entraînement/production).
        b = client.post("/predict/batch", json={"clients": _payload(df)}).json()
        assert b["n_clients"] == 50
        probas = np.array([p["probability"] for p in b["predictions"]])
        np.testing.assert_allclose(probas, expected, atol=1e-6)
        assert b["n_refused"] == int((expected >= trained.threshold).sum())


def test_invalid_input_is_rejected(api):
    _register_champion(1)
    with api() as client:
        assert client.post("/predict", json={"EXT_SOURCE_2": 1.5}).status_code == 422
        assert client.post("/predict/batch", json={"clients": []}).status_code == 422


def test_hot_reload_after_promotion(api):
    v1, _ = _register_champion(1)
    with api() as client:
        assert client.get("/model/info").json()["version"] == v1

        v2, _ = _register_champion(2)  # promotion dans le registre
        # L'API sert encore v1 tant qu'on ne lui demande pas de recharger.
        assert client.get("/model/info").json()["version"] == v1

        r = client.post("/admin/reload").json()
        assert r == {"previous_version": v1, "version": v2, "reloaded": True}
        assert client.post("/predict", json={"EXT_SOURCE_2": 0.5}).json()["model_version"] == v2

        # Retour arrière : l'alias revient sur v1.
        registry.set_champion(v1, reason="retour arrière")
        r = client.post("/admin/reload").json()
        assert r == {"previous_version": v2, "version": v1, "reloaded": True}

        # Rien n'a changé : pas de rechargement inutile.
        assert client.post("/admin/reload").json()["reloaded"] is False


def test_api_serves_alias_not_latest_version(api):
    """Un challenger enregistré mais non promu n'est jamais servi : seul l'alias compte."""
    v1, _ = _register_champion(1)
    train_df, calib_df = fake_labeled(600, 7), fake_labeled(300, 107)
    challenger = training.log_and_register(
        training.train(train_df, calib_df), train_df, run_name="challenger-refusé",
        data_params={"data_version": "v7"},
    )
    assert int(challenger) > int(v1)  # c'est bien la dernière version du registre
    with api() as client:
        assert client.get("/model/info").json()["version"] == v1
        assert client.post("/admin/reload").json()["reloaded"] is False
        assert client.post("/predict", json={"EXT_SOURCE_2": 0.5}).json()["model_version"] == v1


def test_reload_requires_admin_token_when_configured(api, monkeypatch):
    _register_champion(1)
    monkeypatch.setattr(app_main, "settings", replace(app_main.settings, admin_token="secret"))
    with api() as client:
        assert client.post("/admin/reload").status_code == 403
        bad = client.post("/admin/reload", headers={"X-Admin-Token": "faux"})
        assert bad.status_code == 403
        ok = client.post("/admin/reload", headers={"X-Admin-Token": "secret"})
        assert ok.status_code == 200
