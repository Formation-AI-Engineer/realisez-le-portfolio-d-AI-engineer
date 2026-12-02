"""Métriques de décision : coût métier (FN = 10 × FP), seuil optimal et AUC.

Partagées par l'entraînement, la comparaison champion/challenger et la mesure par lot.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from mlops.config import settings

THRESHOLD_GRID = np.linspace(0.05, 0.95, 91)

# Tolérance des comparaisons aux seuils des règles : 0.760 - 0.747 vaut 0.013000000000000012
# en virgule flottante. Sans elle, un écart égal au seuil serait compté comme le dépassant.
EPS = 1e-9


def exceeds(value: float, limit: float) -> bool:
    """``value > limit`` au sens des règles : un écart égal au seuil ne le dépasse pas."""
    return value - limit > EPS


def business_cost(y: np.ndarray, proba: np.ndarray, threshold: float) -> float:
    """Coût métier moyen par demande : (10 × FN + 1 × FP) / n."""
    y = np.asarray(y)
    pred = np.asarray(proba) >= threshold
    fn = np.sum(~pred & (y == 1))
    fp = np.sum(pred & (y == 0))
    return float(settings.cost_fn * fn + settings.cost_fp * fp) / len(y)


def best_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    """Seuil de décision qui minimise le coût métier."""
    costs = [business_cost(y, proba, t) for t in THRESHOLD_GRID]
    return round(float(THRESHOLD_GRID[np.argmin(costs)]), 2)


def evaluate(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """AUC et coût métier au seuil donné."""
    return {
        "auc": float(roc_auc_score(y, proba)),
        "business_cost": business_cost(y, proba, threshold),
    }
