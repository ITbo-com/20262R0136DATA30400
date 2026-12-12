import numpy as np

from scripts.hybrid_files import run_path
from scripts.make_runs import BM25_VARIANTS, fit_bm25
from scripts.review import write_review_run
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
