from src.bm25 import tokenize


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
