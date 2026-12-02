"""Comparer champion et challenger, puis promouvoir ou refuser (étape 3).

**Règle de promotion** (fiche de cadrage), sur le **même jeu de test** (la moitié du dernier
lot labellisé, que le challenger n'a jamais vue) et chacun **à son propre seuil** :

    promouvoir  si  coût du challenger < coût du champion
                ET  AUC du challenger ≥ AUC du champion − ``auc_tolerance``

La tolérance évite de refuser un challenger pour un écart d'AUC dû au hasard ; le coût métier,
lui, doit baisser strictement : c'est l'objectif de l'entreprise.

La décision, promotion ou refus, est toujours écrite dans le Model Registry (tags de la
version du challenger) et dans son run MLflow (métriques sur le jeu de test). Après une
promotion, l'API est prévenue (``POST /admin/reload``) et charge la nouvelle version sans
redémarrer ; si elle ne répond pas, la promotion reste valable : l'API chargera ``@champion``
à son prochain démarrage ou au prochain rechargement.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass

from mlflow.entities.model_registry import ModelVersion

from mlops import drift, drift_reference, registry
from mlops.config import settings
from mlops.data import TARGET_COL
from mlops.metrics import evaluate, exceeds
from mlops.retraining import Challenger
from mlops.training import features_matrix

logger = logging.getLogger("mlops.promotion")


@dataclass(frozen=True)
class PromotionDecision:
    promote: bool
    champion_version: str
    challenger_version: str
    champion: dict[str, float]  # AUC et coût sur le jeu de test commun
    challenger: dict[str, float]
    reason: str


def compare(champion: dict[str, float], challenger: dict[str, float]) -> tuple[bool, str]:
    """Applique la règle de promotion. Renvoie (promouvoir ?, raison lisible)."""
    cost_gain = champion["business_cost"] - challenger["business_cost"]
    auc_diff = challenger["auc"] - champion["auc"]
    figures = (
        f"coût {challenger['business_cost']:.3f} contre {champion['business_cost']:.3f}, "
        f"AUC {challenger['auc']:.3f} contre {champion['auc']:.3f}"
    )
    if not exceeds(cost_gain, 0):
        return False, f"coût non amélioré ({figures})"
    if exceeds(-auc_diff, settings.auc_tolerance):
        return False, f"AUC dégradée au-delà de {settings.auc_tolerance} ({figures})"
    return True, f"coût en baisse de {cost_gain:.3f} ({figures})"


def _evaluate(model, threshold: float, test) -> dict[str, float]:
    proba = model.predict_proba(features_matrix(test))[:, 1]
    return evaluate(test[TARGET_COL].to_numpy(), proba, threshold)


def decide(challenger: Challenger, champion: ModelVersion) -> PromotionDecision:
    """Note champion et challenger sur le jeu de test commun, puis applique la règle."""
    test = challenger.data.test
    champion_metrics = _evaluate(
        registry.load_model(champion.version), registry.threshold_of(champion), test
    )
    challenger_metrics = _evaluate(
        challenger.trained.model, challenger.trained.threshold, test
    )
    promote, reason = compare(champion_metrics, challenger_metrics)
    return PromotionDecision(
        promote=promote,
        champion_version=str(champion.version),
        challenger_version=challenger.version,
        champion=champion_metrics,
        challenger=challenger_metrics,
        reason=reason,
    )


def apply(decision: PromotionDecision, challenger: Challenger, cycle: str) -> None:
    """Écrit la décision dans MLflow et, si le challenger gagne, lui donne ``@champion``.

    Avant de déplacer l'alias, la référence de dérive du nouveau champion est écrite et
    versionnée : le jeu de test commun, noté par le challenger.
    """
    c = registry.client()
    version = c.get_model_version(settings.model_name, decision.challenger_version)
    for name, metrics in (("challenger", decision.challenger), ("champion", decision.champion)):
        for key, value in metrics.items():
            c.log_metric(version.run_id, f"test_{name}_{key}", value)
    registry.tag_version(
        decision.challenger_version,
        {
            registry.DECISION_TAG: "promu" if decision.promote else "refusé",
            registry.DECISION_REASON_TAG: decision.reason,
            registry.COMPARED_WITH_TAG: decision.champion_version,
        },
    )
    if decision.promote:
        # Performance de base du nouveau champion : celle du jeu de test, jamais vu ni pour
        # l'entraînement ni pour le seuil (plus honnête que celle du jeu de calibration).
        registry.tag_version(
            decision.challenger_version,
            {
                registry.BASELINE_AUC_TAG: decision.challenger["auc"],
                registry.BASELINE_COST_TAG: decision.challenger["business_cost"],
            },
        )
        drift_reference.save(
            drift.drift_reference(challenger.trained.model, challenger.data.test),
            decision.challenger_version,
        )
        registry.set_champion(
            decision.challenger_version,
            reason=f"{cycle} : remplace la version {decision.champion_version}, "
            f"{decision.reason}",
        )


def notify_api() -> dict | None:
    """Demande à l'API de recharger ``@champion``. ``None`` si elle ne répond pas."""
    request = urllib.request.Request(
        f"{settings.api_url.rstrip('/')}/admin/reload",
        method="POST",
        headers={"X-Admin-Token": settings.admin_token} if settings.admin_token else {},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError) as exc:
        logger.warning("API non prévenue (%s) : elle chargera @champion plus tard", exc)
        return None


def rollback(reason: str = "retour arrière manuel") -> str:
    """Rend ``@champion`` à la version que le champion actuel a remplacée. Renvoie sa version.

    Rien n'est réentraîné ni redéployé : seul l'alias bouge (puis ``notify_api()``), et la
    référence de dérive de la version rétablie est remise en place depuis le cache DVC.
    """
    current = registry.get_champion()
    if current is None:
        raise LookupError("aucun @champion : rien à annuler")
    previous = current.tags.get(registry.COMPARED_WITH_TAG)
    if previous is None or current.tags.get(registry.DECISION_TAG) != "promu":
        raise LookupError(f"la version {current.version} n'a remplacé aucune version")
    registry.set_champion(previous, reason=f"{reason} (version {current.version} retirée)")
    registry.tag_version(current.version, {registry.DECISION_TAG: "retirée"})
    drift_reference.restore(registry.get_champion())  # la référence suit le champion
    return previous
