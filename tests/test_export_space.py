"""Export des résultats pour la vitrine (palier 2) : seulement des agrégats."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import export_space  # noqa: E402
from export_space import UnsafeExport, clean_record, export_replay  # noqa: E402

RECORD = {
    "replay": "rejeu-test", "batch": 2, "evaluated_batch": 1, "served_version": "3",
    "performance": {"auc": 0.75, "business_cost": 0.54, "n": 25000},
    "score_p_value": 0.5, "drifted_features": ["EXT_SOURCE_2"], "drift_share": 0.05,
    "feature_distances": {"EXT_SOURCE_2": 0.2}, "baseline": {"auc": 0.76},
    "auc_drop": 0.01, "cost_increase": 0.0, "thresholds": {"max_auc_drop": 0.035},
    "initial_performance": {}, "retrain": False, "trigger_reason": "",
    "challenger_version": None, "promoted": None, "promotion_reason": "",
    "test_champion": {}, "test_challenger": {}, "champion_after": "3", "scored_batch": 2,
    "scored_refusal_rate": 0.3, "drift_report": "/home/x/reports/rejeu-test/drift_lot_01.html",
    "duration_s": 12.0,
}


def test_rapport_evidently_retire():
    assert clean_record(RECORD)["drift_report"] is None


@pytest.mark.parametrize("change", [
    {"clients": [{"SK_ID_CURR": 100002}]},                 # champ inconnu
    {"performance": {"auc": 0.75, "scores": [0.1, 0.2]}},  # valeurs individuelles
    {"drifted_features": [0.1] * 3},                       # liste de nombres
    {"trigger_reason": {"x": 1}},                          # valeur composée
])
def test_refuse_ce_qui_sort_de_la_liste_blanche(change):
    with pytest.raises(UnsafeExport):
        clean_record({**RECORD, **change})


def test_export_lisible_par_le_dashboard(tmp_path):
    src = tmp_path / "reports" / "rejeu-test"
    src.mkdir(parents=True)
    (src / "cycles.jsonl").write_text(json.dumps(RECORD) + "\n", encoding="utf-8")
    (src / "drift_lot_01.html").write_text("<html>données</html>", encoding="utf-8")

    out = tmp_path / "space"
    target = export_replay(src, out)
    assert sorted(p.name for p in target.parent.iterdir()) == ["cycles.jsonl"]

    from dashboard.data import load_replay
    replay = load_replay("rejeu-test", root=out)
    assert replay.cycles["drift_report"].isna().all()
    assert replay.cycles.loc[0, "auc"] == pytest.approx(0.75)


def test_cli_rejeu_inconnu(tmp_path, capsys):
    (tmp_path / "r1").mkdir()
    (tmp_path / "r1" / "cycles.jsonl").write_text(json.dumps(RECORD) + "\n", encoding="utf-8")
    assert export_space.main(["--reports", str(tmp_path), "--replay", "absent",
                              "--out", str(tmp_path / "o")]) == 1
    assert export_space.main(["--reports", str(tmp_path), "--out", str(tmp_path / "o")]) == 0


def test_space_assemble_sans_donnees_brutes(tmp_path):
    """Le Space ne reçoit que le dashboard, ses réglages et les exports agrégés."""
    import deploy_space

    files = deploy_space.build(tmp_path / "space")
    assert "dashboard/app.py" in files and "Dockerfile" in files
    allowed = ("dashboard/", "data/")
    extra = [f for f in files if not f.startswith(allowed)]
    assert sorted(extra) == ["Dockerfile", "README.md", "params.yaml", "requirements.txt"]
    assert all(f.endswith("cycles.jsonl") for f in files if f.startswith("data/"))
    assert not any(f.endswith((".html", ".parquet", ".csv", ".joblib", ".pkl")) for f in files)


def test_vitrine_portfolio(tmp_path):
    """Vitrine stlite : page qui monte le dashboard et les seuls exports agrégés."""
    import build_vitrine

    files = build_vitrine.generate(tmp_path / "vitrine")
    assert "index.html" in files and "Dockerfile" not in files
    page = (tmp_path / "vitrine" / "index.html").read_text(encoding="utf-8")
    assert '"entrypoint": "vitrine.py"' in page
    for f in files[1:]:  # chaque fichier copié est monté par la page
        assert f'"./{f}"' in page
    assert not any(f.endswith((".html", ".parquet", ".csv")) for f in files[1:])
