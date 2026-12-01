"""Calibration des seuils de déclenchement sur les lots 1 et 2 (étape 3, tâche 6).

La règle de déclenchement exige une baisse de performance « réelle » : au-delà de ce que le
hasard d'un lot produit à lui seul. Ce hasard se mesure sur les lots 1 et 2, où il n'y a pas
de dérive :

1. le modèle initial (le même que celui de la boucle) note les lots 1 et 2 ;
2. on tire 1 000 lots fictifs de 25 000 demandes avec remise parmi elles (*bootstrap*) ;
3. pour chacun, écart à la performance de base du modèle (AUC et coût sur ses 20 % de
   calibration) : baisse d'AUC et hausse du coût ;
4. seuil = 95e centile de ces écarts : une baisse plus forte a moins de 5 % de chances
   d'être due au seul hasard d'un lot.

Prérequis : ``uv run dvc repro``. Ne touche ni à MLflow ni au journal.

Usage ::

    uv run python scripts/calibrate_trigger.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mlops.config import settings  # noqa: E402
from mlops.data import ID_COL, TARGET_COL, load_reference  # noqa: E402
from mlops.metrics import business_cost  # noqa: E402
from mlops.training import features_matrix, train  # noqa: E402

N_BOOTSTRAP = 1_000
QUANTILE = 0.95
CALIBRATION_BATCHES = (1, 2)


def _labeled(k: int) -> pd.DataFrame:
    features = pd.read_parquet(settings.paths.batch_features(k))
    return features.merge(pd.read_parquet(settings.paths.batch_labels(k)), on=ID_COL)


def main() -> None:
    reference = load_reference()
    train_df, calib_df = train_test_split(
        reference, test_size=0.2, stratify=reference[TARGET_COL],
        random_state=settings.random_seed,
    )
    trained = train(train_df, calib_df)  # identique au modèle initial de la boucle
    base, threshold = trained.metrics, trained.threshold
    print(
        f"Modèle initial : AUC de base {base['auc']:.4f}, coût de base "
        f"{base['business_cost']:.4f}, seuil {threshold:.2f}"
    )

    batches = pd.concat([_labeled(k) for k in CALIBRATION_BATCHES], ignore_index=True)
    y = batches[TARGET_COL].to_numpy()
    proba = trained.model.predict_proba(features_matrix(batches))[:, 1]

    for k in CALIBRATION_BATCHES:
        mask = (batches["batch"] == k).to_numpy()
        auc_drop = base["auc"] - roc_auc_score(y[mask], proba[mask])
        cost_increase = business_cost(y[mask], proba[mask], threshold) - base["business_cost"]
        print(f"Lot {k} réel : baisse d'AUC {auc_drop:+.4f}, hausse du coût {cost_increase:+.4f}")

    rng = np.random.default_rng(settings.random_seed)
    auc_drops, cost_increases = [], []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(y), settings.batch_size)
        auc_drops.append(base["auc"] - roc_auc_score(y[idx], proba[idx]))
        cost_increases.append(business_cost(y[idx], proba[idx], threshold) - base["business_cost"])
    auc_drops, cost_increases = np.array(auc_drops), np.array(cost_increases)

    print(f"\nBootstrap : {N_BOOTSTRAP} lots fictifs de {settings.batch_size} demandes (lots 1–2)")
    print("| Écart | moyenne | écart-type | 95e centile | max |")
    print("|---|---|---|---|---|")
    for name, values in (("baisse d'AUC", auc_drops), ("hausse du coût", cost_increases)):
        print(
            f"| {name} | {values.mean():+.4f} | {values.std():.4f} "
            f"| {np.quantile(values, QUANTILE):+.4f} | {values.max():+.4f} |"
        )
    print(
        f"\nSeuils proposés (params.yaml, section loop) : "
        f"max_auc_drop = {np.quantile(auc_drops, QUANTILE):.3f}, "
        f"max_cost_increase = {np.quantile(cost_increases, QUANTILE):.3f}"
    )


if __name__ == "__main__":
    main()
