import numpy as np
import pytest

from scripts.hybrid_files import candidate_path
from scripts.rerank_files import (choice_path, load_candidates, make_config, model_dir, predict_metrics_path,
                                  score_path, submission_name, train_metrics_path, tune_path)
from src.retrieval import save_run
from src.train_rerank import RerankConfig


def test_file_names_follow_one_rule(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.rerank_files.OUTPUT_DIR", tmp_path)
    assert model_dir("joint", "trainpart", False) == tmp_path / "models" / "rerank_joint_trainpart"
    assert model_dir("single", "full", True) == tmp_path / "models" / "rerank_single_full_debug"
    assert score_path("single", "trainpart", "dev", False) == tmp_path / "rerank" / "rerank_single_trainpart_dev.npz"
    assert train_metrics_path("joint", "trainpart", False) == tmp_path / "metrics" / "rerank_joint.json"
    assert train_metrics_path("joint", "full", True) == tmp_path / "metrics" / "rerank_joint_full_debug.json"
    assert predict_metrics_path("single", "full", False) == tmp_path / "metrics" / "rerank_predict_single_full.json"
    assert tune_path(False) == tmp_path / "metrics" / "rerank_tune.csv"
    assert choice_path(True) == tmp_path / "metrics" / "rerank_choice_debug.json"
    assert submission_name("joint", "trainpart", fused=False, debug=False) == "rerank_joint"
    assert submission_name("single", "full", fused=True, debug=True) == "rerank_single_full_fused_debug"


def test_make_config_is_small_only_for_debug():
    assert make_config("single", debug=False) == RerankConfig(layout="single")
    assert make_config("joint", debug=False, epochs=1).epochs == 1
    small = make_config("joint", debug=True)
    assert (small.epochs, small.max_len, small.review_share, small.group_size) == (1, 128, 64, 4)


def test_load_candidates_stops_when_the_file_is_missing_or_too_shallow(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    queries = [{"query_id": "q1"}]
    with pytest.raises(SystemExit, match="scripts.hybrid"):
        load_candidates("dev", queries, debug=False, depth=2)
    save_run(candidate_path("dev", False), np.array([[4, 5, 6]]), np.array([[0.9, 0.5, 0.1]]), ["q1"])
    rows, scores = load_candidates("dev", queries, debug=False, depth=2)
    assert rows.tolist() == [[4, 5]] and scores.shape == (1, 2)
    with pytest.raises(SystemExit, match="깊이"):
        load_candidates("dev", queries, debug=False, depth=4)
