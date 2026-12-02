"""Décider s'il faut réentraîner, puis entraîner le challenger (étape 3).

**Règle de déclenchement** (fiche de cadrage), évaluée au lot ``k`` sur le lot ``k − 1``,
dont les labels viennent d'arriver :

    réentraîner  si  dérive du score (KS, p < 0,05)
                 ET  (baisse d'AUC > ``max_auc_drop``  OU  hausse du coût > ``max_cost_increase``)

Les deux conditions sont exigées : avec 25 000 demandes, le test KS signale le moindre écart ;
la baisse de performance confirme que l'écart coûte quelque chose. Les baisses sont mesurées
par rapport à la *performance de base* du champion (``registry.baseline_of``).

**Challenger** : mêmes réglages que le champion, seules les données changent.

- Le dernier lot labellisé (``k − 1``) est coupé en deux : une moitié est le **jeu de test
  commun** (jamais vue à l'entraînement, elle sert à comparer champion et challenger) ;
  l'autre moitié rejoint les données récentes.
- Données récentes = lot ``k − 2`` + cette moitié. 20 % servent à choisir le seuil métier
  (il doit refléter la population actuelle), le reste s'ajoute à la référence pour
  l'entraînement.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from mlops.config import settings
from mlops.data import ID_COL, TARGET_COL, load_labels, load_reference
from mlops.drift import DriftResult
from mlops.metrics import exceeds
from mlops.training import TrainedModel, dvc_md5, log_and_register, train

# ------------------------------------------------------------------ déclenchement


@dataclass(frozen=True)
class TriggerDecision:
    retrain: bool
    score_drift: bool
    auc_drop: float
    cost_increase: float
    reason: str


def should_retrain(
    drift: DriftResult, performance: dict[str, float], baseline: dict[str, float]
) -> TriggerDecision:
    """Applique la règle de déclenchement. ``performance`` et ``baseline`` : AUC et coût."""
    auc_drop = baseline["auc"] - performance["auc"]
    cost_increase = performance["business_cost"] - baseline["business_cost"]
    degraded = []
    if exceeds(auc_drop, settings.max_auc_drop):
        degraded.append(f"AUC −{auc_drop:.3f} (seuil {settings.max_auc_drop})")
    if exceeds(cost_increase, settings.max_cost_increase):
        degraded.append(f"coût +{cost_increase:.3f} (seuil {settings.max_cost_increase})")

    if not drift.score_drift:
        reason = f"pas de dérive du score (p = {drift.score_p_value:.2g})"
    elif not degraded:
        reason = "dérive du score, mais performance dans la tolérance"
    else:
        reason = "dérive du score et " + ", ".join(degraded)
    return TriggerDecision(
        retrain=drift.score_drift and bool(degraded),
        score_drift=drift.score_drift,
        auc_drop=auc_drop,
        cost_increase=cost_increase,
        reason=reason,
    )


# ---------------------------------------------------------------------- challenger


def load_labeled_batch(k: int, current_batch: int) -> pd.DataFrame:
    """Demandes du lot ``k`` avec leurs labels, s'ils sont déjà arrivés au lot ``current_batch``."""
    features = pd.read_parquet(settings.paths.batch_features(k))
    return features.merge(load_labels(k, current_batch), on=ID_COL)


@dataclass
class ChallengerData:
    train: pd.DataFrame  # référence + 80 % des données récentes
    calib: pd.DataFrame  # 20 % des données récentes : choix du seuil
    test: pd.DataFrame  # moitié du dernier lot labellisé : jeu de test commun
    batches: list[int]  # lots labellisés utilisés


def _split(df: pd.DataFrame, test_size: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(
        df, test_size=test_size, stratify=df[TARGET_COL], random_state=settings.random_seed
    )


def challenger_data(current_batch: int) -> ChallengerData:
    """Données du challenger au lot ``current_batch`` (labels connus jusqu'au lot précédent)."""
    last = current_batch - 1
    if last < 1:
        raise ValueError("aucun lot labellisé avant le lot 1 : pas de challenger possible")
    batches = [j for j in (last - 1, last) if j >= 1]
    labeled = [load_labeled_batch(j, current_batch) for j in batches]

    newest, test = _split(labeled[-1], settings.test_share)
    recent = pd.concat([*labeled[:-1], newest], ignore_index=True)
    recent_train, calib = _split(recent, 0.2)
    train_df = pd.concat([load_reference(), recent_train], ignore_index=True)
    return ChallengerData(
        train=train_df,
        calib=calib.reset_index(drop=True),
        test=test.reset_index(drop=True),
        batches=batches,
    )


@dataclass
class Challenger:
    version: str
    trained: TrainedModel
    data: ChallengerData


def train_challenger(
    current_batch: int, experiment: str | None = None, tags: dict[str, str] | None = None
) -> Challenger:
    """Entraîne le challenger et l'enregistre dans le Model Registry, **sans le promouvoir**."""
    data = challenger_data(current_batch)
    trained = train(data.train, data.calib)
    ref_md5, batches_md5 = dvc_md5("data/reference.parquet"), dvc_md5("data/batches")
    lots = ", ".join(str(j) for j in data.batches)
    version = log_and_register(
        trained,
        data.train,
        run_name=f"challenger-lot-{current_batch:02d}",
        data_params={
            "data_version": f"{ref_md5[:8]}+{batches_md5[:8]}",
            "reference_md5": ref_md5,
            "batches_md5": batches_md5,
            "training_data": f"référence + lots {lots} (dernier lot sans son jeu de test)",
            "train_rows": len(data.train),
            "calibration_rows": len(data.calib),
            "test_rows": len(data.test),
        },
        tags={"cycle": f"lot {current_batch}", "role": "challenger", **(tags or {})},
        experiment=experiment,
    )
    return Challenger(version, trained, data)
