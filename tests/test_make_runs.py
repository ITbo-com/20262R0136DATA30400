import numpy as np
import pytest

from scripts.hybrid_files import candidate_path, embedding_path, run_path, tag
from scripts.make_runs import fit_bm25, idf_reviews, write_dense_runs
from src.retrieval import load_run, save_embeddings


def test_file_names_follow_one_rule(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    assert tag("bm25plus", debug=True) == "bm25plus_debug"
    assert tag("bm25plus", debug=False) == "bm25plus"
    assert run_path("bm25plus", "dev") == tmp_path / "runs" / "bm25plus_dev.npz"
    assert (embedding_path("dense_listwise_384", "full", "test")
            == tmp_path / "embeddings" / "dense_listwise_384_full_test.npz")
    assert candidate_path("test", debug=True) == tmp_path / "candidates" / "hybrid_debug_test.npz"


def test_idf_reviews_never_include_the_searched_queries():
    trainpart, dev = [{"query_id": "A"}], [{"query_id": "D"}]
    assert idf_reviews("dev", trainpart, dev) == trainpart           # dev 채점: dev 질의의 리뷰는 세지 않음
    assert idf_reviews("test", trainpart, dev) == trainpart + dev    # test: train 20,000건 전부


def test_fit_bm25_uses_title_repeat():
    # A는 제목에 red, B는 features에 red. 제목×1이면 동점, 제목×3이면 A가 위
    catalog = [{"item_id": "A", "title": "red mug", "features": "blue"},
               {"item_id": "B", "title": "blue mug", "features": "red"}]
    _, plain = fit_bm25({"title_repeat": 1, "k1": 3.0, "b": 1.0}, catalog).search(["red"], k=2)
    rows, title3 = fit_bm25({"title_repeat": 3, "k1": 3.0, "b": 1.0}, catalog).search(["red"], k=2)
    assert plain[0, 0] == pytest.approx(plain[0, 1])
    assert rows[0].tolist() == [0, 1] and title3[0, 0] > title3[0, 1]


def test_write_dense_runs_pairs_each_split_with_its_own_model(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    items = ["I0", "I1", "I2"]
    # trainpart 모델: 상품 i = i번째 축 / full 모델: 상품 i = (2 − i)번째 축 → 같은 질의라도 1등이 달라진다
    save_embeddings(embedding_path("toy", "trainpart", "items"), np.eye(3), items)
    save_embeddings(embedding_path("toy", "full", "items"), np.eye(3)[::-1], items)
    save_embeddings(embedding_path("toy", "trainpart", "dev"), np.array([[1.0, 0, 0]]), ["D1"])
    save_embeddings(embedding_path("toy", "full", "test"), np.array([[1.0, 0, 0]]), ["T1"])
    queries = {"dev": [{"query_id": "D1"}], "test": [{"query_id": "T1"}]}
    dev_rows = write_dense_runs("toy", items, queries, depth=3, hint="")
    test_rows, _ = load_run(run_path("toy", "test"), ["T1"])
    assert dev_rows[0, 0] == 0     # dev: trainpart 벡터끼리 → I0
    assert test_rows[0, 0] == 2    # test: full 벡터끼리 → I2


def test_write_dense_runs_stops_when_vectors_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    with pytest.raises(SystemExit, match="dense_encode"):
        write_dense_runs("toy", ["I0"], {"dev": [], "test": []}, depth=1, hint="python -m scripts.dense_encode")
