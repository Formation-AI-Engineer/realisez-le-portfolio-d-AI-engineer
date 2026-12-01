"""Accès au MLflow Model Registry : versions du modèle et alias ``@champion``.

Le modèle servi par l'API n'est jamais désigné par un numéro de version écrit en dur, mais
par l'alias ``@champion``. Promouvoir un modèle (ou revenir en arrière) revient à déplacer
cet alias : l'API n'a pas besoin d'être redéployée.

Chaque version porte en *tags* ce dont l'API a besoin pour décider : son seuil métier et la
version des données sur lesquelles elle a été entraînée. Elle porte aussi sa **performance de
base** (AUC et coût mesurés à l'entraînement) : la boucle s'en sert pour juger si le modèle se
dégrade en production.
"""

from __future__ import annotations

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from mlops.config import settings

THRESHOLD_TAG = "threshold"
DATA_VERSION_TAG = "data_version"
REASON_TAG = "promotion_reason"
DECISION_TAG = "decision"  # promu / refusé (challengers)
DECISION_REASON_TAG = "decision_reason"
COMPARED_WITH_TAG = "compared_with"  # version du champion affrontée
BASELINE_AUC_TAG = "baseline_auc"
BASELINE_COST_TAG = "baseline_cost"


def client() -> MlflowClient:
    """Client MLflow pointé sur le serveur de la configuration."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return MlflowClient()


def model_uri(version: str | int) -> str:
    """URI d'une version précise (``models:/credit-scoring/3``)."""
    return f"models:/{settings.model_name}/{version}"


def load_model(version: str | int):
    """Charge le modèle d'une version précise depuis le registre."""
    client()
    return mlflow.sklearn.load_model(model_uri(version))


def get_champion() -> ModelVersion | None:
    """Version qui porte l'alias ``@champion``, ou ``None`` s'il n'y en a pas encore."""
    try:
        return client().get_model_version_by_alias(settings.model_name, settings.model_alias)
    except MlflowException:
        return None


def tag_version(version: str | int, tags: dict[str, object]) -> None:
    c = client()
    for key, value in tags.items():
        c.set_model_version_tag(settings.model_name, str(version), key, str(value))


def set_champion(version: str | int, reason: str) -> None:
    """Pose l'alias ``@champion`` sur ``version`` (promotion ou retour arrière)."""
    client().set_registered_model_alias(settings.model_name, settings.model_alias, str(version))
    tag_version(version, {REASON_TAG: reason})


def threshold_of(version: ModelVersion) -> float:
    """Seuil métier propre à une version (défaut de la configuration s'il manque)."""
    return float(version.tags.get(THRESHOLD_TAG, settings.decision_threshold))


def baseline_of(version: ModelVersion) -> dict[str, float]:
    """Performance de base d'une version : ses tags, sinon les métriques de son run MLflow."""
    if BASELINE_AUC_TAG in version.tags and BASELINE_COST_TAG in version.tags:
        return {
            "auc": float(version.tags[BASELINE_AUC_TAG]),
            "business_cost": float(version.tags[BASELINE_COST_TAG]),
        }
    metrics = client().get_run(version.run_id).data.metrics
    return {"auc": metrics["auc"], "business_cost": metrics["business_cost"]}
