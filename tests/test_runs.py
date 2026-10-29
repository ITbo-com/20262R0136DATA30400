import json

import numpy as np

from src.runs import Run, load_run, log_metric, rerank_run, run_recall, save_run, write_run_submission

ITEM_IDS = ["I0", "I1", "I2", "I3"]


def make_run():
    return Run(["q1", "q2"], np.array([[2, 0, 1], [3, 1, 0]]), np.array([[0.9, 0.5, 0.1], [0.8, 0.4, 0.2]]))


def test_save_load_roundtrip(tmp_path):
    run = make_run()
    save_run(run, tmp_path / "r.npz")
    back = load_run(tmp_path / "r.npz")
    assert back.query_ids == run.query_ids
    assert (back.item_idx == run.item_idx).all() and np.allclose(back.scores, run.scores)


def test_run_recall():
    assert run_recall(make_run(), ITEM_IDS, {"q1": "I0", "q2": "I0"}, k=2) == 0.5


def test_rerank_run_sorts_by_new_scores():
    out = rerank_run(make_run(), np.array([[0.0, 1.0, 2.0], [3.0, 2.0, 1.0]]))
    assert out.item_idx.tolist() == [[1, 0, 2], [3, 1, 0]]
    assert out.scores[0].tolist() == [2.0, 1.0, 0.0]


def test_write_run_submission_follows_query_order(tmp_path):
    ids = [f"I{i}" for i in range(12)]
    run = Run(["q2", "q1"], np.tile(np.arange(10), (2, 1)), np.zeros((2, 10)))
    path = tmp_path / "s.csv"
    write_run_submission(run, ids, ["q1", "q2"], path)
    assert path.read_text(encoding="utf-8").splitlines()[1].startswith("q1,I0,I1")


def test_log_metric_accumulates(tmp_path):
    path = tmp_path / "m.json"
    log_metric(path, "a", 0.123456)
    log_metric(path, "b", 1)
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 0.12346, "b": 1.0}
