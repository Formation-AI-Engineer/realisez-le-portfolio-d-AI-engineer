"""Dashboard : lecture d'un rejeu (cycles.jsonl) et affichage de la page sans erreur."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def _cycle(k, served, champion_after, *, retrain=False, promoted=None, full=True, n_batches=3):
    """Une ligne de cycles.jsonl, au format écrit par mlops.cycle."""
    rec = {"replay": "rejeu-test", "batch": k, "champion_after": champion_after,
           "scored_batch": k if k <= n_batches else None, "retrain": retrain,
           "promoted": promoted, "trigger_reason": "", "promotion_reason": ""}
    if k == 1:
        return rec | {"evaluated_batch": None, "served_version": None, "performance": {}}
    rec |= {
        "evaluated_batch": k - 1, "served_version": served,
        "performance": {"auc": 0.75 - 0.01 * k, "business_cost": 0.5 + 0.02 * k},
        "score_p_value": 0.5 if k < 3 else 1e-50, "drift_share": 0.0,
        "drifted_features": [] if k < 3 else ["EXT_SOURCE_2"],
        "drift_report": f"/ailleurs/reports/rejeu-test/drift_lot_{k - 1:02d}.html",
    }
    if full:  # champs ajoutés pour le dashboard
        rec |= {
            "baseline": {"auc": 0.76, "business_cost": 0.52},
            "auc_drop": 0.01 * k, "cost_increase": 0.02 * k,
            "thresholds": {"max_auc_drop": 0.013, "max_cost_increase": 0.035,
                           "score_p_value": 0.05, "feature_distance": 0.1},
            "initial_performance": {"auc": 0.74 - 0.02 * k, "business_cost": 0.55 + 0.05 * k},
            "feature_distances": {"EXT_SOURCE_2": 0.05 * k, "AMT_CREDIT": 0.01},
        }
        if retrain:
            rec |= {"test_champion": {"auc": 0.72, "business_cost": 0.6},
                    "test_challenger": {"auc": 0.75, "business_cost": 0.55}}
    return rec


def _write_replay(root, name="rejeu-test", full=True):
    folder = root / name
    folder.mkdir(parents=True)
    cycles = [_cycle(1, None, "1", full=full), _cycle(2, "1", "1", full=full),
              _cycle(3, "1", "2", retrain=True, promoted=True, full=full),
              _cycle(4, "2", "2", retrain=True, promoted=False, full=full)]
    (folder / "cycles.jsonl").write_text(
        "\n".join(json.dumps(c) for c in cycles) + "\n", encoding="utf-8")
    (folder / "drift_lot_02.html").write_text("<html>rapport</html>", encoding="utf-8")
    return folder


def test_load_replay(tmp_path):
    _write_replay(tmp_path)
    assert data.list_replays(tmp_path) == ["rejeu-test"]
    replay = data.load_replay("rejeu-test", tmp_path)

    assert list(replay.evaluated["evaluated_batch"]) == [1, 2, 3]
    assert list(replay.cycles["decision"]) == ["démarrage", "aucune action", "promu", "refusé"]
    # Le lot k est servi par le champion à la fin du cycle k.
    assert replay.version_spans() == [("1", 1, 2), ("2", 3, 3)]
    # Rapports relus dans le dossier du rejeu, même si le chemin enregistré est ailleurs.
    reports = replay.cycles["drift_report"]
    assert reports.iloc[2] == tmp_path / "rejeu-test" / "drift_lot_02.html"
    assert reports.iloc[1] is None  # fichier absent
    assert replay.thresholds["max_cost_increase"] == 0.035
    assert list(replay.distances.index) == [1, 2, 3]
    assert replay.retrains["test_challenger_cost"].tolist() == [0.55, 0.55]


def test_load_old_replay_without_dashboard_fields(tmp_path):
    _write_replay(tmp_path, full=False)
    replay = data.load_replay("rejeu-test", tmp_path)
    assert replay.cycles["initial_cost"].isna().all()
    assert replay.distances.empty
    assert replay.thresholds["score_p_value"] == 0.05  # valeur par défaut


@pytest.mark.parametrize("full", [True, False])
def test_app_renders(tmp_path, monkeypatch, full):
    _write_replay(tmp_path, full=full)
    monkeypatch.setattr(data, "REPORTS_DIR", tmp_path)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, at.exception
    assert at.metric[0].value == "v2"
    assert len(at.dataframe) >= 1


def test_app_without_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "REPORTS_DIR", tmp_path / "vide")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "Aucun rejeu" in at.warning[0].value


@pytest.mark.parametrize("vitrine", [False, True])
def test_app_mode_vitrine(tmp_path, monkeypatch, vitrine):
    """Palier 2 : sur le Space, bandeau explicatif et pas de lien vers un MLflow local."""
    _write_replay(tmp_path)
    monkeypatch.setattr(data, "REPORTS_DIR", tmp_path)
    monkeypatch.setenv("VITRINE", "1" if vitrine else "")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Vitrine en ligne" in i.value for i in at.info) == vitrine
