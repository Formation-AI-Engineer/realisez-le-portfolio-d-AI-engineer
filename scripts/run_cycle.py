"""Rejoue la boucle MLOps (étape 3).

Prérequis : ``docker compose up -d`` (MLflow + Postgres), données préparées (``dvc repro``),
et l'API lancée (``uv run uvicorn app.main:app --port 8080``), sauf avec ``--local``.

Usage ::

    uv run python scripts/run_cycle.py --all           # tout le scénario, de zéro
    uv run python scripts/run_cycle.py --batch 4       # un seul cycle (lot 4)
    uv run python scripts/run_cycle.py --rollback      # rend @champion à la version précédente
    uv run python scripts/run_cycle.py --all --local   # sans API lancée : API dans ce processus

Les rapports de dérive (HTML) et le résumé des cycles sont écrits dans ``reports/<rejeu>/`` ;
chaque cycle est aussi un run MLflow de l'expérience du rejeu.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Sortie lisible : sans barres de progression ni messages d'information de MLflow.
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_LOGGING_LEVEL", "WARNING")
os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")

from mlops import cycle, promotion  # noqa: E402
from mlops.config import settings  # noqa: E402


def _line(r: cycle.CycleReport) -> str:
    parts = [f"Lot {r.batch}"]
    if r.evaluated_batch:
        p = r.performance
        parts.append(
            f"lot {r.evaluated_batch} servi par v{r.served_version} : AUC {p['auc']:.3f}, "
            f"coût {p['business_cost']:.3f}, KS p {r.score_p_value:.1e}, "
            f"features en dérive {len(r.drifted_features)}"
        )
        if r.retrain:
            verdict = "PROMU" if r.promoted else "refusé"
            parts.append(
                f"réentraînement -> v{r.challenger_version} {verdict} ({r.promotion_reason})"
            )
        else:
            parts.append(f"pas de réentraînement ({r.trigger_reason})")
    if r.scored_batch:
        parts.append(f"lot {r.scored_batch} noté par v{r.champion_after}, "
                     f"{r.scored_refusal_rate:.1%} de refus")
    return " | ".join(parts) + f" [{r.duration_s:.0f} s]"


def main() -> None:
    parser = argparse.ArgumentParser(description="Rejoue la boucle MLOps.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="tout le scénario, de zéro")
    group.add_argument("--batch", type=int, help=f"un cycle (1 à {settings.n_batches + 1})")
    group.add_argument("--rollback", action="store_true", help="retour arrière de @champion")
    parser.add_argument("--local", action="store_true", help="API dans ce processus")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s : %(message)s")

    with cycle.api_client(local=args.local) as client:
        if args.rollback:
            version = promotion.rollback()
            print(f"@{settings.model_alias} -> version {version}, API : {cycle.reload_api(client)}")
        elif args.batch:
            if not 1 <= args.batch <= settings.n_batches + 1:
                parser.error(f"--batch doit être entre 1 et {settings.n_batches + 1}")
            replay, experiment = cycle.current_replay()
            print(_line(cycle.run_cycle(args.batch, client, replay, experiment)))
        else:
            start = time.perf_counter()
            reports = cycle.run_all(client, on_cycle=lambda r: print(_line(r), flush=True))
            replay = reports[0].replay
            print(
                f"\nRejeu {replay} terminé en {time.perf_counter() - start:.0f} s : "
                f"{sum(r.retrain for r in reports)} réentraînements, "
                f"{sum(bool(r.promoted) for r in reports)} promotions, "
                f"champion final v{reports[-1].champion_after}. "
                f"Rapports : {cycle.REPORTS / replay}"
            )


if __name__ == "__main__":
    main()
