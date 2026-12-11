import numpy as np
import pytest

from src.retrieval import load_embeddings, load_run, save_embeddings, save_run, top_k


def test_top_k_returns_highest_scores_in_descending_order():
    scores = np.array([[0.1, 0.9, 0.3, 0.7],
                       [5.0, 1.0, 4.0, 2.0]])
    indices, values = top_k(scores, k=2)
    assert indices.tolist() == [[1, 3], [0, 2]]
    assert np.allclose(values, [[0.9, 0.7], [5.0, 4.0]])


def test_top_k_can_return_every_column():
    indices, _ = top_k(np.array([[3.0, 1.0, 2.0]]), k=3)
    assert indices.tolist() == [[0, 2, 1]]


def test_top_k_rejects_k_larger_than_columns():
    with pytest.raises(ValueError):
        top_k(np.zeros((1, 3)), k=4)


# ---------- 순위표·벡터 파일 ----------

def test_run_file_roundtrip(tmp_path):
    rows = np.array([[3, 1], [0, 2]])
    scores = np.array([[0.9, 0.5], [0.8, 0.1]])
    save_run(tmp_path / "runs" / "x_dev.npz", rows, scores, ["q1", "q2"])   # 없는 폴더도 만든다
    got_rows, got_scores = load_run(tmp_path / "runs" / "x_dev.npz", ["q1", "q2"])
    assert got_rows.tolist() == [[3, 1], [0, 2]] and got_rows.dtype == np.int32
    assert np.allclose(got_scores, scores) and got_scores.dtype == np.float32


def test_load_run_rejects_other_query_order(tmp_path):
    save_run(tmp_path / "x.npz", np.zeros((2, 1)), np.zeros((2, 1)), ["q1", "q2"])
    with pytest.raises(ValueError, match="순서가 기대와 다름"):
        load_run(tmp_path / "x.npz", ["q2", "q1"])


def test_embedding_file_roundtrip(tmp_path):
    embs = np.arange(6, dtype=np.float64).reshape(3, 2)
    save_embeddings(tmp_path / "e.npz", embs, ["I1", "I2", "I3"])
    got = load_embeddings(tmp_path / "e.npz", ["I1", "I2", "I3"])
    assert got.dtype == np.float32 and got.tolist() == embs.tolist()


def test_load_embeddings_rejects_other_ids(tmp_path):
    save_embeddings(tmp_path / "e.npz", np.zeros((2, 2)), ["I1", "I2"])
    with pytest.raises(ValueError, match="순서가 기대와 다름"):
        load_embeddings(tmp_path / "e.npz", ["I1", "I2", "I3"])


def test_save_run_rejects_misaligned_arrays(tmp_path):
    with pytest.raises(ValueError):
        save_run(tmp_path / "x.npz", np.zeros((3, 2)), np.zeros((3, 2)), ["q1", "q2"])   # 질의 3줄, ID 2개
    with pytest.raises(ValueError):
        save_run(tmp_path / "x.npz", np.zeros((2, 2)), np.zeros((2, 3)), ["q1", "q2"])   # rows·scores 모양 다름


def test_save_embeddings_rejects_misaligned_ids(tmp_path):
    with pytest.raises(ValueError):
        save_embeddings(tmp_path / "e.npz", np.zeros((3, 2)), ["I1", "I2"])

