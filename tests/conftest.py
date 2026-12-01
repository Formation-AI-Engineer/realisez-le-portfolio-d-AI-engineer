"""Fixtures partagées : un MLflow local et jetable, et de fausses données labellisées."""

import shutil
from dataclasses import replace

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from app import journal
from app import main as app_main
from mlops import config, drift_reference, promotion, registry, retraining, training
from mlops.data import (
    AMOUNT_COLS,
    FEATURES,
    ID_COL,
    RAW_NUMERIC,
    TARGET_COL,
    add_domain_features,
)


def fake_labeled(n: int, seed: int = 0) -> pd.DataFrame:
    """Fausses demandes labellisées : le défaut dépend surtout d'EXT_SOURCE_2."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: rng.uniform(0.0, 1.0, n) for col in RAW_NUMERIC})
    for col in AMOUNT_COLS:
        df[col] = rng.uniform(20_000, 500_000, n)
    for col in ["DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_ID_PUBLISH", "DAYS_REGISTRATION",
                "DAYS_LAST_PHONE_CHANGE"]:
        df[col] = -rng.integers(0, 20_000, n).astype(float)
    df["DAYS_BIRTH"] = -rng.integers(7_000, 25_000, n).astype(float)
    df["OWN_CAR_AGE"] = rng.integers(0, 30, n).astype(float)
    df.loc[: n // 3, "OWN_CAR_AGE"] = np.nan  # des valeurs manquantes, comme dans les données
    df["REGION_RATING_CLIENT_W_CITY"] = rng.integers(1, 4, n).astype(float)
    df["CODE_GENDER_F"] = rng.integers(0, 2, n).astype(float)
    df["EDUCATION_LEVEL"] = rng.integers(0, 5, n).astype(float)
    df["NAME_FAMILY_STATUS_Married"] = rng.integers(0, 2, n).astype(float)
    df = add_domain_features(df)[FEATURES]
    df.insert(0, ID_COL, np.arange(n) + 100_000 * seed)
    df[TARGET_COL] = (df["EXT_SOURCE_2"] + rng.normal(0, 0.15, n) < 0.3).astype(int)
    return df


@pytest.fixture(scope="session")
def _empty_mlflow_db(tmp_path_factory):
    """Base MLflow vide, créée une seule fois (la création du schéma prend ~3 s)."""
    db = tmp_path_factory.mktemp("mlflow") / "empty.db"
    MlflowClient(f"sqlite:///{db}").search_experiments()
    return db


@pytest.fixture
def mlflow_local(tmp_path, monkeypatch, _empty_mlflow_db):
    """Serveur MLflow remplacé par une base SQLite et un dossier d'artefacts temporaires."""
    shutil.copy(_empty_mlflow_db, tmp_path / "mlflow.db")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    s = replace(
        config.settings,
        mlflow_tracking_uri=uri,
        experiment_name="tests",
        journal_enabled=False,
        admin_token="",
        paths=config.Paths(data=tmp_path / "data"),
    )
    for module in (registry, training, retraining, promotion, drift_reference, app_main, journal):
        monkeypatch.setattr(module, "settings", s)

    # DVC remplacé par un cache temporaire : les tests ne touchent ni data/ ni le dépôt.
    cache = tmp_path / "dvc-cache"
    monkeypatch.setattr(drift_reference, "DVC_CACHE", cache)

    def fake_dvc_track(path):
        md5 = drift_reference.file_md5(path)
        drift_reference.cache_path(md5).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, drift_reference.cache_path(md5))

    monkeypatch.setattr(drift_reference, "_dvc_track", fake_dvc_track)
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment("tests", artifact_location=(tmp_path / "artifacts").as_uri())
    return s
