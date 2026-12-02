"""Rejeu complet de la boucle sur un petit scénario factice (MLflow, Postgres, API locale)."""

import json
from dataclasses import replace

import mlflow
import pandas as pd
import pytest

from app import journal
from app import main as app_main
from app.model_service import ChampionService
from mlops import cycle, registry, retraining
from mlops.data import TARGET_COL


@pytest.fixture
def small_scenario(mlflow_local, scenario_files, postgres_journal, monkeypatch, tmp_path):
    """3 lots factices ; le lot 3 dérive : nouvelle échelle d'EXT_SOURCE_2, labels inchangés."""
    path = scenario_files.batch_features(3)
    batch = pd.read_parquet(path)
    batch["EXT_SOURCE_2"] = batch["EXT_SOURCE_2"] ** 3
    batch.to_parquet(path, index=False)

    s = replace(mlflow_local, paths=scenario_files, n_batches=3)
    for module in (cycle, retraining):
        monkeypatch.setattr(module, "settings", s)
    monkeypatch.setattr(cycle, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(app_main, "service", ChampionService())
    return s


def test_full_replay(small_scenario):
    with cycle.api_client(local=True) as client:
        reports = cycle.run_all(client)

    assert [r.batch for r in reports] == [1, 2, 3, 4]
    assert reports[0].evaluated_batch is None and reports[0].scored_batch == 1
    assert reports[-1].evaluated_batch == 3 and reports[-1].scored_batch is None

    # Les lots 1 à 3 ont été servis par l'API et journalisés.
    for k in (1, 2, 3):
        assert len(journal.read_batch(k)) == 400

    # Lot 3 : la dérive dégrade le champion -> réentraînement, décision tracée.
    last = reports[-1]
    assert last.score_p_value < 0.05 and "EXT_SOURCE_2" in last.drifted_features
    assert last.retrain, last.trigger_reason
    assert last.auc_drop is not None and last.cost_increase is not None
    assert last.challenger_version is not None and last.promoted is not None
    challenger = registry.client().get_model_version(
        small_scenario.model_name, last.challenger_version
    )
    assert challenger.tags[cycle.REPLAY_TAG] == reports[0].replay
    assert challenger.tags[registry.DECISION_TAG] in {"promu", "refusé"}
    if last.promoted:
        assert last.champion_after == last.challenger_version
    assert set(last.test_champion) >= {"auc", "business_cost"}
    assert set(last.test_challenger) >= {"auc", "business_cost"}

    # Performance de base et contrefactuel « sans boucle » (modèle initial jamais remplacé).
    assert set(last.baseline) == {"auc", "business_cost"}
    assert last.thresholds["max_cost_increase"] == small_scenario.max_cost_increase
    assert last.feature_distances["EXT_SOURCE_2"] > last.thresholds["feature_distance"]
    assert last.initial_performance["n"] == 400
    # Au lot 1, c'est le modèle initial qui a servi : même performance des deux côtés.
    assert reports[1].initial_performance["auc"] == pytest.approx(reports[1].performance["auc"])

    # Traces : un run MLflow par cycle, le résumé JSON et les rapports HTML.
    experiment = mlflow.get_experiment_by_name(cycle._experiment_name(reports[0].replay))
    runs = mlflow.search_runs([experiment.experiment_id], filter_string="tags.role = 'monitoring'")
    assert len(runs) == 4
    out = cycle.REPORTS / reports[0].replay
    lines = (out / "cycles.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["batch"] for line in lines] == [1, 2, 3, 4]
    assert (out / "drift_lot_03.html").exists()


def test_single_cycle_continues_current_replay(small_scenario):
    with cycle.api_client(local=True) as client:
        replay, _ = cycle.start_replay(client)
        assert cycle.current_replay()[0] == replay
        with pytest.raises(LookupError, match="rejouer d'abord le lot 1"):
            cycle.run_cycle(2, client, *cycle.current_replay())
        cycle.run_cycle(1, client, *cycle.current_replay())
        report = cycle.run_cycle(2, client, *cycle.current_replay())
    assert report.evaluated_batch == 1 and report.performance["n"] == 400
    assert report.performance["default_rate"] == pytest.approx(
        pd.read_parquet(small_scenario.paths.batch_labels(1))[TARGET_COL].mean()
    )
