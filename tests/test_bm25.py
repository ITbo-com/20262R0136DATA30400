import math

import numpy as np
import pytest

from src.bm25 import BM25, tokenize

# 손으로 계산할 수 있는 작은 상품 문서 3개 (stem=False라 단어가 그대로 남는다)
#   d0: red apple          → 길이 2
#   d1: green apple apple  → 길이 3
#   d2: red car            → 길이 2      평균 길이 = 7/3
DOCS = ["red apple", "green apple apple", "red car"]


def fitted(**params) -> BM25:
    return BM25(stem=False, **params).fit(DOCS)


def col(bm25: BM25, word: str) -> int:
    """단어 → W 행렬의 열 번호."""
    return bm25.vectorizer.vocabulary_[word]


# ---------- 토큰화 ----------

def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("These Boots are AMAZING!", stem=False) == ["boots", "amazing"]


def test_tokenize_stems_when_enabled():
    assert tokenize("These Boots are AMAZING!", stem=True) == ["boot", "amaz"]


def test_tokenize_splits_on_punctuation_and_keeps_numbers():
    assert tokenize("2-year-old, size:10", stem=False) == ["2", "year", "old", "size", "10"]


def test_tokenize_drops_contraction_pieces():
    # 정규식이 don't를 don / t로 자르는데, 둘 다 nltk 불용어
    assert tokenize("I don't like it", stem=False) == ["like"]


def test_tokenize_keeps_product_words_that_sklearn_list_would_drop():
    # sklearn ENGLISH_STOP_WORDS였다면 전부 지워졌을 상품 검색 단어들
    assert tokenize("full size top bottom fire", stem=False) == ["full", "size", "top", "bottom", "fire"]


# ---------- fit: 가중치 행렬 W ----------

def test_idf_matches_hand_calculation():
    bm25 = fitted()
    # apple: 3개 중 2개 문서에 등장 → log(1 + (3 - 2 + 0.5) / (2 + 0.5)) = log(1.6)
    assert bm25.idf[col(bm25, "apple")] == pytest.approx(math.log(1.6), rel=1e-5)
    # car: 1개 문서에만 등장 → log(1 + 2.5 / 1.5). 드문 단어라 더 크다
    assert bm25.idf[col(bm25, "car")] == pytest.approx(math.log(1 + 2.5 / 1.5), rel=1e-5)


def test_weight_matches_hand_calculation():
    bm25 = fitted(k1=1.2, b=0.75)
    # d1의 apple: tf=2, 문서 길이 3, 평균 길이 7/3
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / (7 / 3))
    expected = math.log(1.6) * 2 * (1.2 + 1) / (2 + norm)
    assert bm25.weights[1, col(bm25, "apple")] == pytest.approx(expected, rel=1e-5)


def test_weight_is_zero_for_absent_word():
    bm25 = fitted()
    assert bm25.weights[0, col(bm25, "car")] == 0


def test_invalid_query_tf_is_rejected():
    with pytest.raises(ValueError):
        BM25(query_tf="square")


# ---------- search ----------

def scores_by_doc(bm25: BM25, query: str) -> dict[int, float]:
    """질의 1개 → {문서 번호: 점수} (문서 전부)."""
    indices, scores = bm25.search([query], k=len(DOCS))
    return dict(zip(indices[0].tolist(), scores[0].tolist()))


def test_search_ranks_matching_doc_first():
    indices, scores = fitted().search(["apple"], k=2)
    # apple이 두 번 나온 d1 > 한 번 나온 d0, 점수는 내림차순
    assert indices.tolist() == [[1, 0]]
    assert scores[0, 0] > scores[0, 1] > 0


def test_raw_query_tf_multiplies_by_count():
    bm25 = fitted(query_tf="raw")
    s = scores_by_doc(bm25, "red red red green")
    assert s[0] == pytest.approx(3 * bm25.weights[0, col(bm25, "red")], rel=1e-5)


def test_log_query_tf_uses_log1p_of_count():
    bm25 = fitted(query_tf="log")
    s = scores_by_doc(bm25, "red red red green")
    assert s[0] == pytest.approx(math.log1p(3) * bm25.weights[0, col(bm25, "red")], rel=1e-5)


def test_query_tf_changes_ranking():
    # red 3번 + green 1번: raw는 red 문서(d0, d2)가 위, binary는 드문 단어 green이 있는 d1이 1등
    raw_indices, _ = fitted(query_tf="raw").search(["red red red green"], k=3)
    binary_indices, _ = fitted(query_tf="binary").search(["red red red green"], k=3)
    assert raw_indices[0, -1] == 1
    assert binary_indices[0, 0] == 1


def test_unknown_words_give_zero_scores_without_error():
    indices, scores = fitted().search(["banana kiwi"], k=2)
    assert indices.shape == (1, 2)
    assert np.all(scores == 0)


def test_batching_does_not_change_results():
    bm25 = fitted()
    queries = ["apple", "red car", "red apple"]   # 동점이 없는 질의들
    one_by_one = bm25.search(queries, k=3, batch_size=1)
    all_at_once = bm25.search(queries, k=3, batch_size=250)
    assert np.array_equal(one_by_one[0], all_at_once[0])
    assert np.allclose(one_by_one[1], all_at_once[1])


# ---------- 리뷰 IDF (질의 쪽 가중치) ----------
# 리뷰 묶음 3개: apple은 3개 모두, red·car는 1개, green은 0개, banana는 상품 단어장에 없음
REVIEWS = ["apple red", "apple", "apple car banana"]


def test_query_idf_is_off_by_default():
    bm25 = fitted()
    assert bm25.query_idf is None
    s = scores_by_doc(bm25, "red apple")
    expected = bm25.weights[0, col(bm25, "red")] + bm25.weights[0, col(bm25, "apple")]
    assert s[0] == pytest.approx(expected, rel=1e-5)


def test_query_idf_matches_hand_calculation():
    bm25 = fitted().fit_query_idf(REVIEWS)
    # N = 3. apple: df_r 3 → log(1 + 0.5/3.5) = log(8/7), red: df_r 1 → log(1 + 2.5/1.5) = log(8/3)
    assert bm25.query_idf[col(bm25, "apple")] == pytest.approx(math.log(8 / 7), rel=1e-5)
    assert bm25.query_idf[col(bm25, "red")] == pytest.approx(math.log(8 / 3), rel=1e-5)
    # 리뷰에 흔한 단어일수록 질의 가중치가 작다
    assert bm25.query_idf[col(bm25, "apple")] < bm25.query_idf[col(bm25, "red")]


def test_query_idf_is_largest_for_words_absent_from_reviews():
    bm25 = fitted().fit_query_idf(REVIEWS)
    # green: 리뷰에 없음 → df_r 0 → log(1 + 3.5/0.5) = log 8 (가장 큼)
    assert bm25.query_idf[col(bm25, "green")] == pytest.approx(math.log(8), rel=1e-5)
    assert bm25.query_idf.max() == bm25.query_idf[col(bm25, "green")]


def test_search_multiplies_query_words_by_query_idf():
    bm25 = fitted().fit_query_idf(REVIEWS)
    s = scores_by_doc(bm25, "red apple")
    expected = (bm25.weights[0, col(bm25, "red")] * math.log(8 / 3)
                + bm25.weights[0, col(bm25, "apple")] * math.log(8 / 7))
    assert s[0] == pytest.approx(expected, rel=1e-5)


def test_fit_query_idf_again_replaces_old_values():
    # dev → test 순서로 같은 BM25에 다시 부르는 흐름: 두 번째 호출이 앞의 값을 덮어쓴다
    bm25 = fitted().fit_query_idf(REVIEWS).fit_query_idf(["red"])
    # N = 1. red: df_r 1 → log(1 + 0.5/1.5)
    assert bm25.query_idf[col(bm25, "red")] == pytest.approx(math.log(1 + 0.5 / 1.5), rel=1e-5)


def test_refit_resets_query_idf():
    bm25 = fitted().fit_query_idf(REVIEWS)
    bm25.fit(DOCS)
    assert bm25.query_idf is None
