"""Entraînement du modèle LightGBM et enregistrement dans MLflow (étapes 2 et 3).

Un entraînement produit un modèle **et son seuil métier**, calculé sur un jeu de calibration
distinct. Les deux sont enregistrés ensemble : le run MLflow garde les réglages, les métriques
et la version des données (empreinte DVC) ; la version du Model Registry porte le seuil.

Usage (modèle initial, entraîné sur la référence, puis promu ``@champion``) ::

    uv run python -m mlops.training
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass

import lightgbm as lgb
import mlflow
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split

from mlops import registry
from mlops.config import ROOT, settings
from mlops.data import FEATURES, TARGET_COL, load_reference
from mlops.metrics import best_threshold, evaluate

# Réglages standard, identiques pour le champion et les challengers : seules les données changent.
LGBM_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    class_weight="balanced",
    random_state=42,
    verbose=-1,
)

SKOPS_TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
]


def features_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Les 21 features, dans l'ordre attendu par le modèle, en flottants (comme dans l'API)."""
    return df[FEATURES].astype("float64")


def fit(df: pd.DataFrame) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(**LGBM_PARAMS).fit(features_matrix(df), df[TARGET_COL])


@dataclass
class TrainedModel:
    model: lgb.LGBMClassifier
    threshold: float
    metrics: dict[str, float]


def train(train_df: pd.DataFrame, calib_df: pd.DataFrame) -> TrainedModel:
    """Entraîne sur ``train_df``, puis calcule seuil et métriques sur ``calib_df``."""
    model = fit(train_df)
    y = calib_df[TARGET_COL].to_numpy()
    proba = model.predict_proba(features_matrix(calib_df))[:, 1]
    threshold = best_threshold(y, proba)
    return TrainedModel(model, threshold, evaluate(y, proba, threshold))


# ------------------------------------------------------------------- traçabilité


def dvc_md5(path: str) -> str:
    """Empreinte DVC d'une sortie du pipeline (``dvc.lock``) : la version des données."""
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8"))
    for stage in lock["stages"].values():
        for out in stage.get("outs", []):
            if out["path"] == path:
                return out["md5"]
    raise KeyError(f"{path} absent de dvc.lock (lancer `uv run dvc repro`)")


def git_commit() -> str:
    """Commit du code d'entraînement, suffixé ``+modifs`` si du code n'est pas commité."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        dirty = git("status", "--porcelain", "--untracked-files=no", "--", "mlops")
        return git("rev-parse", "--short", "HEAD") + ("+modifs" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


# --------------------------------------------------------------------- MLflow


def log_and_register(
    trained: TrainedModel,
    train_df: pd.DataFrame,
    *,
    run_name: str,
    data_params: dict[str, object],
    tags: dict[str, str] | None = None,
    experiment: str | None = None,
) -> str:
    """Enregistre le run (réglages, métriques, données) et crée une version du modèle.

    Renvoie le numéro de la nouvelle version. L'alias ``@champion`` n'est pas déplacé ici :
    c'est une décision séparée (promotion). Les tags sont posés sur le run **et** sur la
    version. ``experiment`` : expérience MLflow (défaut : celle de la configuration).
    """
    registry.client()
    mlflow.set_experiment(experiment or settings.experiment_name)
    X = features_matrix(train_df)
    example = X.dropna().head(3)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(LGBM_PARAMS)
        mlflow.log_params({**data_params, "git_commit": git_commit()})
        mlflow.log_metrics({"threshold": trained.threshold, **trained.metrics})
        mlflow.set_tags(tags or {})
        info = mlflow.sklearn.log_model(
            trained.model,
            name="model",
            signature=infer_signature(example, trained.model.predict_proba(example)[:, 1]),
            input_example=example,
            registered_model_name=settings.model_name,
            # Format skops (sans pickle) : seuls ces types sont autorisés au rechargement.
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
    version = str(info.registered_model_version)
    registry.tag_version(
        version,
        {
            registry.THRESHOLD_TAG: trained.threshold,
            registry.DATA_VERSION_TAG: data_params.get("data_version", "inconnue"),
            registry.BASELINE_AUC_TAG: trained.metrics["auc"],
            registry.BASELINE_COST_TAG: trained.metrics["business_cost"],
            **(tags or {}),
        },
    )
    return version


def train_initial(
    experiment: str | None = None, tags: dict[str, str] | None = None
) -> tuple[str, TrainedModel]:
    """Modèle initial : entraîné sur la référence, enregistré, puis promu ``@champion``."""
    reference = load_reference()
    train_df, calib_df = train_test_split(
        reference,
        test_size=0.2,
        stratify=reference[TARGET_COL],
        random_state=settings.random_seed,
    )
    trained = train(train_df, calib_df)
    version = log_and_register(
        trained,
        train_df,
        run_name="initial",
        data_params={
            "data_version": dvc_md5("data/reference.parquet"),
            "training_data": "reference",
            "train_rows": len(train_df),
            "calibration_rows": len(calib_df),
        },
        tags={"cycle": "initial", **(tags or {})},
        experiment=experiment,
    )
    # Référence de dérive : les demandes de calibration, que le modèle n'a pas vues.
    # Imports locaux : Evidently (extra « monitoring ») n'est pas requis par l'API.
    from mlops import drift_reference
    from mlops.drift import drift_reference as build_drift_reference

    drift_reference.save(build_drift_reference(trained.model, calib_df), version)
    registry.set_champion(version, reason="modèle initial (référence)")
    return version, trained


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne le modèle initial et le promeut.")
    parser.add_argument(
        "--force", action="store_true", help="remplacer un @champion déjà en place"
    )
    args = parser.parse_args()

    current = registry.get_champion()
    if current is not None and not args.force:
        print(f"Un @champion existe déjà (version {current.version}). Utiliser --force.")
        return

    version, trained = train_initial()
    m = trained.metrics
    print(
        f"Version {version} -> @{settings.model_alias} : AUC {m['auc']:.3f}, "
        f"coût {m['business_cost']:.3f}, seuil {trained.threshold:.2f}"
    )


if __name__ == "__main__":
    main()
