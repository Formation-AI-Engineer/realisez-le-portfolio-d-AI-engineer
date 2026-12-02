"""Lecture des résultats d'un rejeu pour le dashboard.

Source unique : ``reports/<rejeu>/cycles.jsonl`` (une ligne par cycle, écrite par
``mlops.cycle``) et les rapports Evidently HTML du même dossier. Pas d'appel à MLflow ni à
Postgres : le dashboard fonctionne aussi sur des résultats exportés (palier 2, Space Hugging
Face). Le dossier des rejeux se règle avec la variable ``REPORTS_DIR``.

Les rejeux anciens n'ont pas tous les champs (performance de base, contrefactuel, distances
par feature…) : les colonnes absentes valent NaN et le dashboard masque ce qu'il ne peut pas
tracer.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = Path(os.environ.get("REPORTS_DIR", ROOT / "reports"))

# Seuils par défaut quand le rejeu ne les a pas enregistrés (rejeux antérieurs au dashboard).
DEFAULT_THRESHOLDS = {"score_p_value": 0.05, "feature_distance": 0.1}


def list_replays(root: Path | None = None) -> list[str]:
    """Rejeux disponibles, du plus récent au plus ancien."""
    root = root or REPORTS_DIR
    if not root.is_dir():
        return []
    return sorted((p.parent.name for p in root.glob("*/cycles.jsonl")), reverse=True)


def _params_thresholds() -> dict[str, float]:
    params = ROOT / "params.yaml"
    if not params.exists():
        return {}
    loop = yaml.safe_load(params.read_text(encoding="utf-8")).get("loop", {})
    return {k: loop[k] for k in ("max_auc_drop", "max_cost_increase") if k in loop}


def _get(d: dict | None, key: str):
    return (d or {}).get(key)


def _decision(rec: dict) -> str:
    if rec.get("evaluated_batch") is None:
        return "démarrage"
    if not rec.get("retrain"):
        return "aucune action"
    return "promu" if rec.get("promoted") else "refusé"


@dataclass
class Replay:
    name: str
    cycles: pd.DataFrame  # une ligne par cycle (lot k)
    distances: pd.DataFrame  # lot évalué × feature (vide si non enregistré)
    thresholds: dict[str, float]

    @property
    def evaluated(self) -> pd.DataFrame:
        """Cycles qui ont évalué un lot (tous sauf le premier)."""
        return self.cycles[self.cycles["evaluated_batch"].notna()]

    @property
    def retrains(self) -> pd.DataFrame:
        return self.cycles[self.cycles["retrain"]]

    def served_versions(self) -> pd.DataFrame:
        """Version en service pour chaque lot servi : celle du champion à la fin du cycle k."""
        served = self.cycles[self.cycles["scored_batch"].notna()]
        return pd.DataFrame({"lot": served["scored_batch"].astype(int),
                             "version": served["champion_after"].astype(str)})

    def version_spans(self) -> list[tuple[str, int, int]]:
        """Périodes de service : (version, premier lot, dernier lot)."""
        spans: list[tuple[str, int, int]] = []
        for lot, version in self.served_versions().itertuples(index=False):
            if spans and spans[-1][0] == version:
                spans[-1] = (version, spans[-1][1], lot)
            else:
                spans.append((version, lot, lot))
        return spans


def load_replay(name: str, root: Path | None = None) -> Replay:
    folder = (root or REPORTS_DIR) / name
    records = [json.loads(line) for line in
               (folder / "cycles.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    rows, distances, thresholds = [], {}, {}
    for rec in records:
        perf, base, init = rec.get("performance"), rec.get("baseline"), rec.get(
            "initial_performance")
        report = rec.get("drift_report")
        report_path = folder / Path(report).name if report else None
        rows.append({
            "lot_cycle": rec["batch"],
            "evaluated_batch": rec.get("evaluated_batch"),
            "served_version": rec.get("served_version"),
            "auc": _get(perf, "auc"),
            "cost": _get(perf, "business_cost"),
            "refusal_rate": _get(perf, "refusal_rate"),
            "baseline_auc": _get(base, "auc"),
            "baseline_cost": _get(base, "business_cost"),
            "initial_auc": _get(init, "auc"),
            "initial_cost": _get(init, "business_cost"),
            "auc_drop": rec.get("auc_drop"),
            "cost_increase": rec.get("cost_increase"),
            "score_p_value": rec.get("score_p_value"),
            "drifted_features": rec.get("drifted_features") or [],
            "drift_share": rec.get("drift_share"),
            "retrain": bool(rec.get("retrain")),
            "trigger_reason": rec.get("trigger_reason", ""),
            "challenger_version": rec.get("challenger_version"),
            "promoted": rec.get("promoted"),
            "promotion_reason": rec.get("promotion_reason", ""),
            "test_champion_cost": _get(rec.get("test_champion"), "business_cost"),
            "test_challenger_cost": _get(rec.get("test_challenger"), "business_cost"),
            "test_champion_auc": _get(rec.get("test_champion"), "auc"),
            "test_challenger_auc": _get(rec.get("test_challenger"), "auc"),
            "champion_after": rec.get("champion_after"),
            "scored_batch": rec.get("scored_batch"),
            "drift_report": report_path if report_path and report_path.exists() else None,
            "duration_s": rec.get("duration_s"),
            "decision": _decision(rec),
        })
        if rec.get("feature_distances") and rec.get("evaluated_batch") is not None:
            distances[rec["evaluated_batch"]] = rec["feature_distances"]
        thresholds.update(rec.get("thresholds") or {})

    cycles = pd.DataFrame(rows)
    for col in ("auc", "cost", "baseline_auc", "baseline_cost", "initial_auc", "initial_cost",
                "auc_drop", "cost_increase", "score_p_value", "test_champion_cost",
                "test_challenger_cost", "test_champion_auc", "test_challenger_auc"):
        cycles[col] = pd.to_numeric(cycles[col], errors="coerce")
    dist = pd.DataFrame(distances).T.sort_index() if distances else pd.DataFrame()
    dist.index.name = "lot"
    return Replay(name=name, cycles=cycles, distances=dist,
                  thresholds={**DEFAULT_THRESHOLDS, **_params_thresholds(), **thresholds})
