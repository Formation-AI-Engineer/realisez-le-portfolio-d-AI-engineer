"""Fixtures partagées : un MLflow local et jetable, et de fausses données labellisées."""

from dataclasses import replace

import mlflow
import numpy as np
import pandas as pd
import pytest

from mlops import config, registry, training
from mlops.data import FEATURES, ID_COL, TARGET_COL


def fake_labeled(n: int, seed: int = 0) -> pd.DataFrame:
    """Fausses demandes labellisées : le défaut dépend surtout d'EXT_SOURCE_2."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: rng.uniform(0.0, 1.0, n) for col in FEATURES})
    df.insert(0, ID_COL, np.arange(n))
    df[TARGET_COL] = (df["EXT_SOURCE_2"] + rng.normal(0, 0.15, n) < 0.3).astype(int)
    return df


@pytest.fixture
def mlflow_local(tmp_path, monkeypatch):
    """Serveur MLflow remplacé par une base SQLite et un dossier d'artefacts temporaires."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    s = replace(
        config.settings,
        mlflow_tracking_uri=uri,
        experiment_name="tests",
        journal_enabled=False,
        admin_token="",
    )
    for module in (registry, training):
        monkeypatch.setattr(module, "settings", s)
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment("tests", artifact_location=(tmp_path / "artifacts").as_uri())
    return s
