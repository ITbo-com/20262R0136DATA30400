import numpy as np

from src.bm25 import BM25, tokenize, topk_search

DOCS = ["red apple fruit", "green apples", "car engine oil", "apple pie recipe with apples"]


def test_tokenize_lowercases_stems_and_drops_stopwords():
    assert tokenize("The Apples are RED") == ["appl", "red"]


def test_bm25_ranks_matching_doc_first():
    bm = BM25().fit(DOCS)
    idx, _ = topk_search(bm, bm.transform_queries(["engine oil"]), None, 2)
    assert idx[0, 0] == 2


def test_bm25_matches_formula():
    bm = BM25(k1=1.2, b=0.75).fit(DOCS)
    scores = bm.score(bm.transform_queries(["red"]))[0]
    # 문서 길이(토큰 수) 3,2,3,4 → 평균 3. "red"는 문서 0(길이 3)에 1번만 등장
    idf = np.log1p((4 - 1 + 0.5) / (1 + 0.5))
    tf_part = 1 * (1.2 + 1) / (1 + 1.2 * (1 - 0.75 + 0.75 * 3 / 3))
    assert np.isclose(scores[0], idf * tf_part)
    assert (scores[1:] == 0).all()


def test_topk_search_respects_mask():
    bm = BM25().fit(DOCS)
    idx, _ = topk_search(bm, bm.transform_queries(["engine oil"]), np.array([True, True, False, True]), 3)
    assert 2 not in idx[0]


def test_set_params_rebuilds_weights():
    bm = BM25(k1=1.2).fit(DOCS)
    q = bm.transform_queries(["apple"])
    before = bm.score(q).copy()
    bm.set_params(k1=0.5, b=0.75)
    assert not np.allclose(before, bm.score(q))


def test_binary_queries_count_each_word_once():
    bm = BM25().fit(DOCS)
    assert bm.transform_queries(["apple apple"], binary=True).data.tolist() == [1.0]
