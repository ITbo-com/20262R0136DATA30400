import numpy as np
import pytest

from scripts.hybrid_files import candidate_path, embedding_path, run_path, tag
from scripts.make_runs import (BM25_VARIANTS, TRAINPART_BM25, bm25_splits, fit_bm25, idf_reviews, write_bm25_runs,
                               write_dense_runs)
from src.retrieval import load_run, save_embeddings
from src.text import query_text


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
    assert idf_reviews("trainpart", trainpart, dev) == trainpart     # trainpart: dev와 같은 재료


def test_fit_bm25_uses_title_repeat():
    # A는 제목에 red, B는 features에 red. 제목×1이면 동점, 제목×3이면 A가 위
    catalog = [{"item_id": "A", "title": "red mug", "features": "blue"},
               {"item_id": "B", "title": "blue mug", "features": "red"}]
    _, plain = fit_bm25({"title_repeat": 1, "k1": 3.0, "b": 1.0}, catalog).search(["red"], k=2)
    rows, title3 = fit_bm25({"title_repeat": 3, "k1": 3.0, "b": 1.0}, catalog).search(["red"], k=2)
    assert plain[0, 0] == pytest.approx(plain[0, 1])
    assert rows[0].tolist() == [0, 1] and title3[0, 0] > title3[0, 1]


def review_query(qid: str, text: str) -> dict:
    return {"query_id": qid, "item_id": "A", "reviews": [{"text": text}]}


def test_write_bm25_runs_counts_review_idf_without_the_searched_queries(tmp_path, monkeypatch):
    # bm25plus: dev·trainpart 순위표는 trainpart 리뷰로만, test 순위표는 train 전부(trainpart + dev)로 센 리뷰 IDF를 써야 한다
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    catalog = [{"item_id": "A", "title": "red mug"}, {"item_id": "B", "title": "blue mug"},
               {"item_id": "C", "title": "red blue cup"}]
    trainpart, dev, test = [review_query("T1", "red mug")], [review_query("D1", "blue cup")], [review_query("E1", "red blue")]
    rows_of = write_bm25_runs("bm25plus", catalog, trainpart, dev, test, depth=3, debug=True,
                              splits=("dev", "test", "trainpart"))
    assert list(rows_of) == ["dev", "test", "trainpart"]
    for split, queries, idf_from in (("dev", dev, trainpart), ("test", test, trainpart + dev),
                                     ("trainpart", trainpart, trainpart)):
        expected = fit_bm25(BM25_VARIANTS["bm25plus"], catalog).fit_query_idf([query_text(q) for q in idf_from])
        want_rows, want_scores = expected.search([query_text(q) for q in queries], k=3)
        rows, scores = load_run(run_path("bm25plus_debug", split), [q["query_id"] for q in queries])   # debug → _debug 이름
        assert rows.tolist() == want_rows.tolist()
        assert np.allclose(scores, want_scores)


def test_write_dense_runs_pairs_each_split_with_its_own_model(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    items = ["I0", "I1", "I2"]
    # trainpart 모델: 상품 i = i번째 축 / full 모델: 상품 i = (2 − i)번째 축 → 같은 질의라도 1등이 달라진다
    save_embeddings(embedding_path("toy", "trainpart", "items"), np.eye(3), items)
    save_embeddings(embedding_path("toy", "full", "items"), np.eye(3)[::-1], items)
    save_embeddings(embedding_path("toy", "trainpart", "dev"), np.array([[1.0, 0, 0]]), ["D1"])
    save_embeddings(embedding_path("toy", "full", "test"), np.array([[1.0, 0, 0]]), ["T1"])
    queries = {"dev": [{"query_id": "D1"}], "test": [{"query_id": "T1"}]}
    rows = write_dense_runs("toy", items, queries, depth=3, hint="")
    test_rows, _ = load_run(run_path("toy", "test"), ["T1"])
    assert rows["dev"][0, 0] == 0  # dev: trainpart 벡터끼리 → I0
    assert test_rows[0, 0] == 2    # test: full 벡터끼리 → I2


def test_write_dense_runs_stops_when_vectors_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    with pytest.raises(SystemExit, match="dense_encode"):
        write_dense_runs("toy", ["I0"], {"dev": [], "test": []}, depth=1, hint="python -m scripts.dense_encode")


def test_write_dense_runs_searches_trainpart_queries_with_the_trainpart_model(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    items = ["I0", "I1", "I2"]
    save_embeddings(embedding_path("toy", "trainpart", "items"), np.eye(3), items)
    save_embeddings(embedding_path("toy", "trainpart", "trainpart"), np.array([[0, 1.0, 0]]), ["Q1"])
    rows = write_dense_runs("toy", items, {"trainpart": [{"query_id": "Q1"}]}, depth=3, hint="")
    assert list(rows) == ["trainpart"] and rows["trainpart"][0, 0] == 1
    assert load_run(run_path("toy", "trainpart"), ["Q1"])[0][0, 0] == 1


def test_bm25_splits_add_trainpart_only_for_the_candidate_bm25():
    splits = bm25_splits(trainpart_only=False)
    assert list(splits) == list(BM25_VARIANTS)
    assert all(splits[name] == ("dev", "test") for name in BM25_VARIANTS if name != TRAINPART_BM25)
    assert splits[TRAINPART_BM25] == ("dev", "test", "trainpart")
    assert bm25_splits(trainpart_only=True) == {TRAINPART_BM25: ("trainpart",)}


def test_fit_bm25_can_attach_reviews_to_items():
    # "wobble"은 상품 설명에 없고 B의 예전 리뷰에만 있다 → 붙인 색인에서만 B가 검색된다
    catalog = [{"item_id": "A", "title": "red mug"}, {"item_id": "B", "title": "blue mug"}]
    variant = {"title_repeat": 1, "k1": 3.0, "b": 1.0}
    _, plain = fit_bm25(variant, catalog).search(["wobble"], k=2)
    rows, scores = fit_bm25(variant, catalog, (np.array([1]), ["does not wobble"])).search(["wobble"], k=2)
    assert plain.max() == 0
    assert rows[0, 0] == 1 and scores[0, 0] > 0 and scores[0, 1] == 0
