"""Tests du journal des prédictions (Postgres)."""

import math
import os
from dataclasses import replace

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

from app import journal
from app import main as app_main
from app.model_service import ChampionService
from mlops import registry, training
from mlops.data import FEATURES
from tests.conftest import fake_labeled
from tests.test_api import _payload

DB_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://scoring:scoring@localhost:5432/scoring"
)


def test_clean_replaces_nan_by_null():
    assert journal._clean({"a": float("nan"), "b": 1.5, "c": None}) == {
        "a": None,
        "b": 1.5,
        "c": None,
    }


def test_disabled_journal_never_blocks_predictions(mlflow_local, monkeypatch):
    # Journal désactivé (fixture) : l'API répond normalement, journaled = False.
    version = training.log_and_register(
        training.train(fake_labeled(600, 1), fake_labeled(300, 2)),
        fake_labeled(600, 1),
        run_name="journal-off",
        data_params={"data_version": "v"},
    )
    registry.set_champion(version, reason="test")
    monkeypatch.setattr(app_main, "service", ChampionService())
    with TestClient(app_main.app) as client:
        r = client.post("/predict/batch", json={"clients": _payload(fake_labeled(5, 3))})
        assert r.status_code == 200
        assert r.json()["journaled"] is False


def test_unreachable_database_is_best_effort(monkeypatch):
    s = replace(
        journal.settings,
        journal_enabled=True,
        database_url="postgresql://x:x@localhost:1/none",
    )
    monkeypatch.setattr(journal, "settings", s)
    journal.close()
    ok = journal.log_predictions(
        ids=[1], batches=[1], features=fake_labeled(1)[FEATURES], proba=np.array([0.3]),
        decisions=["accordé"], model_version="1", threshold=0.5, latency_ms=1.0,
    )
    assert ok is False
    journal.close()


@pytest.fixture
def postgres_journal(monkeypatch):
    """Journal branché sur un vrai Postgres, dans une table de test (ignoré sans base)."""
    try:
        psycopg.connect(DB_URL, connect_timeout=2).close()
    except psycopg.OperationalError:
        pytest.skip("Postgres injoignable (docker compose up -d db)")
    monkeypatch.setattr(journal, "TABLE", "predictions_test")
    monkeypatch.setattr(
        journal, "settings", replace(journal.settings, journal_enabled=True, database_url=DB_URL)
    )
    journal.close()
    with psycopg.connect(DB_URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS predictions_test")
    yield DB_URL
    journal.close()
    with psycopg.connect(DB_URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS predictions_test")


def test_batch_is_journaled_with_model_version(mlflow_local, postgres_journal, monkeypatch):
    version = training.log_and_register(
        training.train(fake_labeled(600, 1), fake_labeled(300, 2)),
        fake_labeled(600, 1),
        run_name="journal",
        data_params={"data_version": "v"},
    )
    registry.set_champion(version, reason="test")
    monkeypatch.setattr(app_main, "service", ChampionService())

    df = fake_labeled(40, 5)
    clients = [{**c, "batch": 3} for c in _payload(df)]
    with TestClient(app_main.app) as client:
        r = client.post("/predict/batch", json={"clients": clients}).json()
    assert r["journaled"] is True

    with psycopg.connect(postgres_journal) as conn:
        rows = conn.execute(
            "SELECT sk_id_curr, batch, model_version, probability, decision, features,"
            " request_id FROM predictions_test ORDER BY id"
        ).fetchall()
    assert len(rows) == 40
    assert [row[0] for row in rows] == df["SK_ID_CURR"].tolist()
    assert {row[1] for row in rows} == {3}
    assert {row[2] for row in rows} == {version}
    assert len({row[6] for row in rows}) == 1  # un seul appel
    expected = {p["SK_ID_CURR"]: p for p in r["predictions"]}
    for sk_id, _, _, proba, decision, features, _ in rows:
        assert proba == pytest.approx(expected[sk_id]["probability"], abs=1e-6)
        assert decision == expected[sk_id]["decision"]
        assert set(features) == set(FEATURES)  # ratios compris
    # Valeurs manquantes stockées en null (OWN_CAR_AGE manque pour un tiers des demandes).
    first = rows[0][5]
    assert first["OWN_CAR_AGE"] is None or not math.isnan(first["OWN_CAR_AGE"])
    assert any(row[5]["OWN_CAR_AGE"] is None for row in rows)


def test_read_batch_keeps_last_scoring(postgres_journal):
    df = fake_labeled(5, 6)
    for proba, version in ((0.2, "1"), (0.9, "2")):  # le lot 4 est noté deux fois
        assert journal.log_predictions(
            ids=df["SK_ID_CURR"].tolist(), batches=[4] * 5, features=df[FEATURES],
            proba=np.full(5, proba), decisions=["accordé"] * 5, model_version=version,
            threshold=0.5, latency_ms=1.0,
        )
    batch = journal.read_batch(4)
    assert len(batch) == 5
    assert set(batch["model_version"]) == {"2"}
    assert batch["probability"].tolist() == [0.9] * 5
    assert set(batch.columns[4:]) == set(FEATURES)
    with pytest.raises(LookupError):
        journal.read_batch(99)
    journal.reset()
    with pytest.raises(LookupError):
        journal.read_batch(4)
