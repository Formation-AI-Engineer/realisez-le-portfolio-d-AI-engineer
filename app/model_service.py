"""Le modèle servi : la version qui porte l'alias ``@champion``, rechargeable à chaud.

Rechargement sans coupure : la nouvelle version est **entièrement chargée** avant de remplacer
l'ancienne, en une seule affectation. Une requête en cours garde le modèle qu'elle a pris au
départ ; la suivante utilise le nouveau. Aucun redémarrage ni redéploiement de l'API.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from mlops import registry
from mlops.data import add_domain_features
from mlops.training import features_matrix


class NoChampionError(RuntimeError):
    """Aucune version ne porte l'alias ``@champion`` (modèle initial pas encore entraîné)."""


@dataclass(frozen=True)
class ServedModel:
    model: Any
    version: str
    run_id: str
    threshold: float
    data_version: str
    loaded_at: datetime


class ChampionService:
    def __init__(self) -> None:
        self._served: ServedModel | None = None
        self._reload_lock = threading.Lock()  # un seul rechargement à la fois

    @property
    def served(self) -> ServedModel | None:
        return self._served

    def refresh(self) -> tuple[str | None, ServedModel]:
        """Charge la version ``@champion`` si elle a changé. Renvoie (ancienne version, servie)."""
        with self._reload_lock:
            champion = registry.get_champion()
            if champion is None:
                raise NoChampionError("aucun modèle @champion dans le registre")
            previous = self._served
            version = str(champion.version)
            if previous is not None and previous.version == version:
                return previous.version, previous
            # Chargement par numéro de version (et non par alias) : on charge exactement
            # la version lue ci-dessus, même si l'alias bouge entre-temps.
            model = mlflow.sklearn.load_model(registry.model_uri(version))
            self._served = ServedModel(
                model=model,
                version=version,
                run_id=champion.run_id,
                threshold=registry.threshold_of(champion),
                data_version=champion.tags.get(registry.DATA_VERSION_TAG, "inconnue"),
                loaded_at=datetime.now(timezone.utc),
            )
            return (previous.version if previous else None), self._served

    def predict(self, clients: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, ServedModel]:
        """Probabilités de défaut, features vues par le modèle, et modèle qui a répondu."""
        served = self._served  # une seule lecture : le même modèle pour tout le lot
        if served is None:
            raise NoChampionError("aucun modèle chargé")
        X = features_matrix(add_domain_features(clients))
        return served.model.predict_proba(X)[:, 1], X, served
