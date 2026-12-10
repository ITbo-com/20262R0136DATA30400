"""BM25 어휘 검색: 토큰화 → 상품×단어 가중치 행렬 W → 질의 행렬과 곱해서 점수."""
import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer

_WORD_RE = re.compile(r"[a-z0-9]+")
_STEMMER = SnowballStemmer("english")


def _load_stopwords() -> frozenset[str]:
    """nltk 영어 불용어 198개. 데이터가 없는 컴퓨터(Colab, SageMaker 등)에서는 처음 한 번 내려받는다."""
    try:
        return frozenset(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return frozenset(stopwords.words("english"))


STOP_WORDS = _load_stopwords()


@lru_cache(maxsize=None)
def _stem(word: str) -> str:
    """같은 단어를 매번 다시 스테밍하지 않도록 결과를 기억해 둔다 (리뷰에는 같은 단어가 계속 반복됨)."""
    return _STEMMER.stem(word)


def tokenize(text: str, stem: bool = True) -> list[str]:
    """소문자 → 영숫자 덩어리만 추출 → 불용어 제거 → (선택) 스테밍."""
    words = [w for w in _WORD_RE.findall(text.lower()) if w not in STOP_WORDS]
    return [_stem(w) for w in words] if stem else words
