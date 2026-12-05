"""Exporte les résultats d'un rejeu pour la vitrine en ligne (palier 2).

Seul ``cycles.jsonl`` est exporté : une ligne par cycle, avec des métriques agrégées sur
le lot (AUC, coût métier, taux de refus, p-value de dérive du score, distance de dérive par
feature, décisions). Les rapports Evidently HTML restent en local : leurs nuages de points
contiennent des valeurs individuelles des clients Home Credit, qui ne doivent pas être
publiées.

Chaque ligne est contrôlée par liste blanche : un champ inconnu (ajouté plus tard à
``mlops.cycle``), une valeur imbriquée qui n'est pas un nombre ou une liste trop longue
arrêtent l'export. Il vaut mieux un export refusé qu'une donnée brute publiée par mégarde.

Usage ::

    uv run python scripts/export_space.py                    # dernier rejeu
    uv run python scripts/export_space.py --replay rejeu-20261202-123526
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "space" / "data"

# Champs de premier niveau autorisés, et forme attendue de leur valeur.
SCALAR_FIELDS = {
    "replay", "batch", "evaluated_batch", "served_version", "score_p_value", "drift_share",
    "auc_drop", "cost_increase", "retrain", "trigger_reason", "challenger_version",
    "promoted", "promotion_reason", "champion_after", "scored_batch", "scored_refusal_rate",
    "duration_s",
}
METRIC_FIELDS = {  # dictionnaires de métriques agrégées : nom -> nombre
    "performance", "baseline", "initial_performance", "test_champion", "test_challenger",
    "thresholds", "feature_distances",
}
LIST_FIELDS = {"drifted_features"}  # noms de features
DROPPED_FIELDS = {"drift_report"}  # chemin local d'un rapport non exporté

MAX_FEATURES = 50  # le modèle en surveille 21 ; au-delà, ce ne sont plus des noms de features


class UnsafeExport(ValueError):
    """Une ligne contient un champ ou une valeur qui n'a pas sa place dans la vitrine."""


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def clean_record(rec: dict) -> dict:
    """Ligne exportable, ou ``UnsafeExport`` si elle sort de la liste blanche."""
    out = {}
    for key, value in rec.items():
        if key in DROPPED_FIELDS:
            out[key] = None
        elif key in SCALAR_FIELDS:
            if isinstance(value, (dict, list)):
                raise UnsafeExport(f"{key} : valeur composée inattendue")
            out[key] = value
        elif key in METRIC_FIELDS:
            if not isinstance(value, dict) or len(value) > MAX_FEATURES:
                raise UnsafeExport(f"{key} : dictionnaire de métriques attendu")
            bad = [k for k, v in value.items() if v is not None and not _is_number(v)]
            if bad:
                raise UnsafeExport(f"{key} : valeurs non numériques ({', '.join(bad)})")
            out[key] = value
        elif key in LIST_FIELDS:
            if not isinstance(value, list) or len(value) > MAX_FEATURES \
                    or not all(isinstance(v, str) for v in value):
                raise UnsafeExport(f"{key} : liste de noms de features attendue")
            out[key] = value
        else:
            raise UnsafeExport(f"champ inconnu : {key}")
    return out


def export_replay(replay_dir: Path, out_root: Path = DEFAULT_OUT) -> Path:
    """Écrit ``out_root/<rejeu>/cycles.jsonl`` nettoyé et renvoie son chemin."""
    lines = (replay_dir / "cycles.jsonl").read_text(encoding="utf-8").splitlines()
    records = [clean_record(json.loads(line)) for line in lines if line.strip()]
    if not records:
        raise UnsafeExport(f"{replay_dir.name} : aucun cycle")
    target = out_root / replay_dir.name / "cycles.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                      encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replay", help="nom du rejeu (défaut : le plus récent)")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    replays = sorted(p.parent.name for p in args.reports.glob("*/cycles.jsonl"))
    if not replays:
        print(f"Aucun rejeu dans {args.reports}", file=sys.stderr)
        return 1
    name = args.replay or replays[-1]
    if name not in replays:
        print(f"Rejeu inconnu : {name} (disponibles : {', '.join(replays)})", file=sys.stderr)
        return 1
    try:
        target = export_replay(args.reports / name, args.out)
    except UnsafeExport as exc:
        print(f"Export refusé : {exc}", file=sys.stderr)
        return 2
    print(f"Exporté : {target.relative_to(ROOT) if target.is_relative_to(ROOT) else target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
