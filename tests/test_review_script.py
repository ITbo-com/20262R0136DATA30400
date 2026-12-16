import json

import numpy as np
import pytest

from scripts.hybrid_files import run_path
from scripts.make_runs import BM25_VARIANTS, fit_bm25
from scripts.review import main, match_path, read_match, write_review_run, write_vote_run
from src.retrieval import load_run
from src.text import query_text


def query(qid, item, text):
    return {"query_id": qid, "item_id": item, "reviews": [{"text": text}] * 5}


def test_write_review_run_attaches_every_train_review(tmp_path, monkeypatch):
    # trainpart(C)와 dev(B)의 리뷰가 모두 붙어야 한다: test는 train 20,000건을 다 쓴다. test 리뷰는 질의로만 쓴다
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    catalog = [{"item_id": "A", "title": "red mug"}, {"item_id": "B", "title": "blue mug"},
               {"item_id": "C", "title": "green cup"}]
    train = [query("T", "C", "spill"), query("D", "B", "wobble")]
    test = [{"query_id": "E1", "reviews": [{"text": "wobble"}]}, {"query_id": "E2", "reviews": [{"text": "spill"}]}]
    rows, scores = write_review_run(catalog, train, test, depth=3, debug=True)
    assert rows[:, 0].tolist() == [1, 2] and (scores[:, 0] > 0).all()

    docs = (np.array([2, 1]), [query_text(q) for q in train])
    want = fit_bm25(BM25_VARIANTS["bm25plus"], catalog, docs).fit_query_idf(docs[1]).search(["wobble", "spill"], k=3)
    saved = load_run(run_path("bm25plus_reviews_debug", "test"), ["E1", "E2"])
    assert (saved[0] == want[0]).all() and np.allclose(saved[1], want[1])


def test_write_vote_run_searches_only_train_reviews_and_returns_catalog_rows(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    catalog = [{"item_id": "A", "title": "wobble wobble"}, {"item_id": "B", "title": "blue mug"},
               {"item_id": "C", "title": "green cup"}]
    train = [query("T", "C", "spill"), query("D", "B", "wobble")]
    test = [{"query_id": "E1", "reviews": [{"text": "wobble"}]}, {"query_id": "E2", "reviews": [{"text": "spill"}]}]
    rows, scores = write_vote_run(catalog, train, test, debug=True)
    # 상품 설명은 보지 않는다: 설명에 wobble이 있는 A(행 0)는 예전 리뷰가 없으므로 나오지 않는다
    assert rows.tolist() == [[1, 2], [2, 1]] and (scores[:, 0] > scores[:, 1]).all()
    saved = load_run(run_path("reviews_only_debug", "test"), ["E1", "E2"])
    assert (saved[0] == rows).all() and np.allclose(saved[1], scores)


def test_meta_replaces_the_time_score_so_it_needs_the_time_option(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["review", "--votes", "--meta"])
    with pytest.raises(SystemExit):
        main()
    assert "--meta는" in capsys.readouterr().err


@pytest.mark.parametrize("options", (["--unique", "--base", "rerank"], ["--votes", "--time", "--unique", "--base", "rerank"],
                                     ["--votes", "--time", "--meta", "--unique"]))
def test_unique_needs_the_final_scores_of_the_reranked_list(options, tmp_path, monkeypatch, capsys):
    # 확률의 계수는 최종 점수(리뷰 글 + 시각 + 리뷰 정보)를 더한 재순위화 순위표에서만 맞췄다
    monkeypatch.setattr("scripts.rerank_files.OUTPUT_DIR", tmp_path)   # 막지 못해도 실제 결과 파일은 건드리지 않게
    monkeypatch.setattr("sys.argv", ["review", *options])
    with pytest.raises(SystemExit):
        main()
    assert "--unique는" in capsys.readouterr().err


def test_read_match_stops_when_the_rerank_setting_changed(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.review.OUTPUT_DIR", tmp_path)
    (tmp_path / "metrics").mkdir()
    source = {"layout": "single", "K": 200}
    match_path(False).write_text(json.dumps({"weights": [1], "missing": 0.1, "source": source}), encoding="utf-8")
    assert read_match(source, False)["missing"] == 0.1
    with pytest.raises(SystemExit):
        read_match({**source, "K": 100}, False)
