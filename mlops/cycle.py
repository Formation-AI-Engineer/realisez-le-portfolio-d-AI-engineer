"""Un cycle de la boucle MLOps, et le rejeu complet du scénario (étape 3).

Au lot ``k`` (une « semaine »), dans l'ordre :

1. **Évaluer le lot k − 1** : ses prédictions sont relues dans le journal (Postgres) et
   jointes aux labels qui viennent d'arriver. Performance (AUC, coût) au seuil de la version
   qui a servi, dérive par rapport à la référence de cette version (rapport Evidently HTML).
2. **Décider** : règle de déclenchement (``retraining.should_retrain``).
3. Si besoin, **réentraîner** le challenger, le **comparer** au champion sur le même jeu de
   test, le **promouvoir ou le refuser**, puis demander à l'API de recharger ``@champion``.
4. **Servir le lot k** : ses demandes sont envoyées à l'API, qui les note et les journalise.

Chaque cycle est tracé dans un run MLflow de suivi (métriques, décision, rapport de dérive)
et dans ``reports/<rejeu>/cycles.jsonl``.

Un **rejeu** regroupe un scénario complet : modèle initial, puis cycles 1 à N + 1 (le dernier
cycle évalue le lot N sans servir de nouveau lot). Chaque rejeu a sa propre expérience MLflow ;
le nom du modèle dans le registre ne change pas, car c'est celui que sert l'API.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import httpx
import mlflow
import pandas as pd
from mlflow.entities.model_registry import ModelVersion

from app import journal
from mlops import drift_reference, promotion, registry, retraining
from mlops.config import ROOT, settings
from mlops.data import ID_COL, TARGET_COL, load_batch, load_labels
from mlops.drift import (
    FEATURE_THRESHOLD,
    SCORE_COL,
    SCORE_P_VALUE,
    measure_drift,
    measure_performance,
)
from mlops.training import features_matrix, train_initial

logger = logging.getLogger("mlops.cycle")

REPORTS = ROOT / "reports"
REPLAY_TAG = "replay"


@dataclass
class CycleReport:
    replay: str
    batch: int  # lot k du cycle
    evaluated_batch: int | None = None  # lot k − 1, dont les labels viennent d'arriver
    served_version: str | None = None  # version qui avait noté le lot évalué
    performance: dict[str, float] = field(default_factory=dict)
    score_p_value: float | None = None
    drifted_features: list[str] = field(default_factory=list)
    drift_share: float | None = None
    feature_distances: dict[str, float] = field(default_factory=dict)  # dérive par feature
    # Performance de base de la version servie, et écarts à cette base (règle de déclenchement).
    baseline: dict[str, float] = field(default_factory=dict)
    auc_drop: float | None = None
    cost_increase: float | None = None
    thresholds: dict[str, float] = field(default_factory=dict)  # seuils appliqués
    # Même lot noté par le modèle initial du rejeu, comme si la boucle n'existait pas.
    initial_performance: dict[str, float] = field(default_factory=dict)
    retrain: bool = False
    trigger_reason: str = ""
    challenger_version: str | None = None
    promoted: bool | None = None
    promotion_reason: str = ""
    test_champion: dict[str, float] = field(default_factory=dict)  # jeu de test commun
    test_challenger: dict[str, float] = field(default_factory=dict)
    champion_after: str | None = None
    scored_batch: int | None = None  # lot k, noté par l'API à la fin du cycle
    scored_refusal_rate: float | None = None
    drift_report: str | None = None
    duration_s: float = 0.0


# ------------------------------------------------------------------------------ API


@contextmanager
def api_client(local: bool = False) -> Iterator[httpx.Client]:
    """Client de l'API : celle qui tourne à ``API_URL``, ou une API dans ce processus."""
    headers = {"X-Admin-Token": settings.admin_token} if settings.admin_token else {}
    if local:
        from fastapi.testclient import TestClient

        from app.main import app

        with TestClient(app, headers=headers) as client:
            yield client
        return
    with httpx.Client(base_url=settings.api_url, headers=headers, timeout=600) as client:
        try:
            client.get("/health").raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"API injoignable à {settings.api_url} : la lancer "
                "(uv run uvicorn app.main:app --port 8080) ou utiliser --local"
            ) from exc
        yield client


def reload_api(client: httpx.Client) -> dict | None:
    response = client.post("/admin/reload")
    if response.status_code != 200:
        logger.warning("Rechargement refusé par l'API : %s", response.text)
        return None
    return response.json()


def _records(df: pd.DataFrame) -> list[dict]:
    """Lignes JSON : NaN -> null (valeur manquante pour l'API)."""
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


def score_batch(client: httpx.Client, k: int) -> dict:
    """Envoie les demandes du lot ``k`` à l'API (``POST /predict/batch``)."""
    response = client.post("/predict/batch", json={"clients": _records(load_batch(k))})
    response.raise_for_status()
    body = response.json()
    if not body["journaled"]:
        raise RuntimeError("le lot n'a pas été journalisé : vérifier Postgres (DATABASE_URL)")
    return body


# ------------------------------------------------------------------------- évaluation


def initial_version(replay: str) -> ModelVersion | None:
    """Modèle initial d'un rejeu : sa première version dans le registre."""
    versions = registry.client().search_model_versions(f"name = '{settings.model_name}'")
    mine = [v for v in versions if v.tags.get(REPLAY_TAG) == replay]
    return min(mine, key=lambda v: int(v.version)) if mine else None


def counterfactual_performance(k: int, current_batch: int, version: ModelVersion):
    """Performance qu'aurait eue ``version`` sur le lot ``k`` (sans boucle : jamais remplacée)."""
    df = load_batch(k).merge(load_labels(k, current_batch), on=ID_COL, how="inner")
    proba = registry.load_model(version.version).predict_proba(features_matrix(df))[:, 1]
    return measure_performance(df[TARGET_COL].to_numpy(), proba, registry.threshold_of(version))


def evaluate_batch(k: int, current_batch: int, html_path: Path | None = None):
    """Performance et dérive du lot ``k``, tel qu'il a été servi (journal + labels)."""
    try:
        served = journal.read_batch(k)
    except LookupError as exc:
        raise LookupError(f"{exc} : rejouer d'abord le lot {k}") from exc
    df = served.merge(load_labels(k, current_batch), on=ID_COL, how="inner")
    version_str = df["model_version"].mode().iloc[0]
    version = registry.client().get_model_version(settings.model_name, version_str)

    performance = measure_performance(
        df[TARGET_COL].to_numpy(), df["probability"].to_numpy(), float(df["threshold"].iloc[0])
    )
    current = features_matrix(df)
    current[SCORE_COL] = df["probability"].to_numpy()
    drift = measure_drift(drift_reference.load(version), current, html_path)
    return version, performance, drift


# ----------------------------------------------------------------------------- cycle


def current_replay() -> tuple[str, str]:
    """Rejeu en cours et son expérience MLflow, lus sur le ``@champion``."""
    champion = registry.get_champion()
    if champion is None:
        raise LookupError("aucun @champion : lancer d'abord un rejeu complet (--all)")
    replay = champion.tags.get(REPLAY_TAG)
    if replay is None:
        return "hors-rejeu", settings.experiment_name
    return replay, _experiment_name(replay)


def _experiment_name(replay: str) -> str:
    return f"{settings.experiment_name}-{replay}"


def _log_cycle(report: CycleReport, experiment: str) -> None:
    registry.client()
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"cycle-lot-{report.batch:02d}"):
        mlflow.set_tags({"role": "monitoring", REPLAY_TAG: report.replay,
                         "batch": report.batch, "trigger_reason": report.trigger_reason,
                         "promotion_reason": report.promotion_reason})
        params = {"served_version": report.served_version,
                  "challenger_version": report.challenger_version,
                  "champion_after": report.champion_after}
        mlflow.log_params({k: v for k, v in params.items() if v is not None})
        metrics = {
            **report.performance,
            "score_p_value": report.score_p_value,
            "drift_share": report.drift_share,
            "auc_drop": report.auc_drop,
            **{f"initial_{k}": v for k, v in report.initial_performance.items()
               if k in ("auc", "business_cost")},
            "cost_increase": report.cost_increase,
            "retrain": float(report.retrain),
            "promoted": None if report.promoted is None else float(report.promoted),
            "scored_refusal_rate": report.scored_refusal_rate,
        }
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        if report.drift_report:
            mlflow.log_artifact(report.drift_report)


def run_cycle(k: int, client: httpx.Client, replay: str, experiment: str) -> CycleReport:
    """Cycle du lot ``k`` : évaluer k − 1, décider, réentraîner/promouvoir, servir k."""
    start = time.perf_counter()
    report = CycleReport(replay=replay, batch=k)
    out_dir = REPORTS / replay

    if 2 <= k <= settings.n_batches + 1:
        report.evaluated_batch = k - 1
        html = out_dir / f"drift_lot_{k - 1:02d}.html"
        served, performance, drift = evaluate_batch(k - 1, k, html)
        report.served_version = str(served.version)
        report.performance = performance
        report.score_p_value = drift.score_p_value
        report.drifted_features = drift.drifted_features
        report.drift_share = drift.drift_share
        report.feature_distances = drift.feature_distances
        report.drift_report = str(html)

        report.baseline = registry.baseline_of(served)
        initial = initial_version(replay)
        if initial is not None:
            report.initial_performance = counterfactual_performance(k - 1, k, initial)

        trigger = retraining.should_retrain(drift, performance, report.baseline)
        report.retrain, report.trigger_reason = trigger.retrain, trigger.reason
        report.auc_drop, report.cost_increase = trigger.auc_drop, trigger.cost_increase
        report.thresholds = {"max_auc_drop": settings.max_auc_drop,
                             "max_cost_increase": settings.max_cost_increase,
                             "score_p_value": SCORE_P_VALUE,
                             "feature_distance": FEATURE_THRESHOLD}
        if trigger.retrain:
            challenger = retraining.train_challenger(k, experiment, tags={REPLAY_TAG: replay})
            decision = promotion.decide(challenger, registry.get_champion())
            promotion.apply(decision, challenger, cycle=f"lot {k}")
            report.challenger_version = challenger.version
            report.promoted, report.promotion_reason = decision.promote, decision.reason
            report.test_champion, report.test_challenger = decision.champion, decision.challenger
            if decision.promote:
                reload_api(client)

    report.champion_after = str(registry.get_champion().version)
    if k <= settings.n_batches:
        body = score_batch(client, k)
        report.scored_batch = k
        report.scored_refusal_rate = body["n_refused"] / body["n_clients"]

    report.duration_s = round(time.perf_counter() - start, 1)
    _log_cycle(report, experiment)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "cycles.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(report), ensure_ascii=False) + "\n")
    return report


def start_replay(client: httpx.Client) -> tuple[str, str]:
    """Nouveau rejeu : journal vidé, nouvelle expérience, nouveau modèle initial promu."""
    replay = "rejeu-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    experiment = _experiment_name(replay)
    journal.reset()
    train_initial(experiment, tags={REPLAY_TAG: replay})
    reload_api(client)
    return replay, experiment


def run_all(client: httpx.Client, on_cycle=None) -> list[CycleReport]:
    """Rejoue tout le scénario de zéro : cycles 1 à N + 1."""
    replay, experiment = start_replay(client)
    reports = []
    for k in range(1, settings.n_batches + 2):
        report = run_cycle(k, client, replay, experiment)
        reports.append(report)
        if on_cycle:
            on_cycle(report)
    return reports
