"""Mesure de la dérive et de la performance d'un lot (étape 3).

Deux questions, deux mesures :

- **Le monde a-t-il changé ?** (dérive, sans labels) Evidently compare le lot à la
  *référence de dérive* : des demandes que le modèle servi n'a pas vues à l'entraînement,
  avec le score qu'il leur a donné.
    - **score prédit** : test de Kolmogorov-Smirnov, dérive si p < 0,05 (règle du cadrage) ;
      c'est le signal qui déclenche ;
    - **chaque feature** : distance (Wasserstein pour les colonnes continues, Jensen-Shannon
      pour celles à quelques valeurs), dérive au-delà de 0,1 ; c'est le diagnostic (quelles
      colonnes bougent). Une distance ne s'affole pas avec la taille de l'échantillon,
      contrairement à une p-value.
- **Le modèle se trompe-t-il davantage ?** (performance, avec les labels arrivés en retard)
  AUC et coût métier au seuil du modèle qui a servi le lot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift

from mlops.data import FEATURES
from mlops.metrics import evaluate

SCORE_COL = "score"

# Colonnes à quelques valeurs (0/1, niveaux) : comparées comme des catégories.
DISCRETE_FEATURES = [
    "CODE_GENDER_F",
    "EDUCATION_LEVEL",
    "NAME_FAMILY_STATUS_Married",
    "REGION_RATING_CLIENT_W_CITY",
]
CONTINUOUS_FEATURES = [f for f in FEATURES if f not in DISCRETE_FEATURES]

SCORE_METHOD, SCORE_P_VALUE = "ks", 0.05
CONTINUOUS_METHOD, DISCRETE_METHOD, FEATURE_THRESHOLD = "wasserstein", "jensenshannon", 0.1


@dataclass
class DriftResult:
    score_p_value: float
    feature_distances: dict[str, float] = field(default_factory=dict)

    @property
    def score_drift(self) -> bool:
        return self.score_p_value < SCORE_P_VALUE

    @property
    def drifted_features(self) -> list[str]:
        """Features en dérive, de la plus touchée à la moins touchée."""
        drifted = {f: d for f, d in self.feature_distances.items() if d > FEATURE_THRESHOLD}
        return sorted(drifted, key=drifted.get, reverse=True)

    @property
    def drift_share(self) -> float:
        return len(self.drifted_features) / len(self.feature_distances)


def drift_reference(model, holdout: pd.DataFrame) -> pd.DataFrame:
    """Référence de dérive : features de demandes non vues à l'entraînement + score du modèle."""
    from mlops.training import features_matrix  # import local : évite un import circulaire

    ref = features_matrix(holdout)
    ref[SCORE_COL] = model.predict_proba(ref)[:, 1]
    return ref.reset_index(drop=True)


def _dataset(df: pd.DataFrame) -> Dataset:
    definition = DataDefinition(
        numerical_columns=[*CONTINUOUS_FEATURES, SCORE_COL],
        categorical_columns=DISCRETE_FEATURES,
    )
    return Dataset.from_pandas(df[[*FEATURES, SCORE_COL]], data_definition=definition)


def measure_drift(
    reference: pd.DataFrame, current: pd.DataFrame, html_path: Path | None = None
) -> DriftResult:
    """Compare ``current`` à ``reference`` (colonnes : les 21 features + ``score``).

    Si ``html_path`` est donné, le rapport Evidently interactif y est enregistré.
    """
    metrics = [ValueDrift(column=SCORE_COL, method=SCORE_METHOD, threshold=SCORE_P_VALUE)]
    metrics += [
        ValueDrift(column=c, method=CONTINUOUS_METHOD, threshold=FEATURE_THRESHOLD)
        for c in CONTINUOUS_FEATURES
    ]
    metrics += [
        ValueDrift(column=c, method=DISCRETE_METHOD, threshold=FEATURE_THRESHOLD)
        for c in DISCRETE_FEATURES
    ]
    snapshot = Report(metrics).run(
        current_data=_dataset(current), reference_data=_dataset(reference)
    )
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_path))

    values = {m["config"]["column"]: float(m["value"]) for m in snapshot.dict()["metrics"]}
    p_value = values.pop(SCORE_COL)
    return DriftResult(score_p_value=p_value, feature_distances=values)


def measure_performance(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """AUC et coût métier au seuil du modèle qui a servi, plus le taux de refus."""
    proba = np.asarray(proba)
    return {
        **evaluate(y, proba, threshold),
        "refusal_rate": float(np.mean(proba >= threshold)),
        "default_rate": float(np.mean(y)),
        "n": int(len(y)),
    }
