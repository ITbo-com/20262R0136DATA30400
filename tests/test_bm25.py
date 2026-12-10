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
