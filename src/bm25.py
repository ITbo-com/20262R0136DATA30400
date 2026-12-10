"""BM25 어휘 검색: 토큰화 → 상품×단어 가중치 행렬 W → 질의 행렬과 곱해서 점수."""
import re
from functools import lru_cache

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer

from src.retrieval import top_k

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


QUERY_TF_MODES = ("raw", "log", "binary")  # 질의 안에서 여러 번 나온 단어를 몇 번으로 칠지


class BM25:
    """Okapi BM25 검색기.

    fit: 상품 문서들 → 가중치 행렬 W [상품 수 × 단어 수]를 미리 계산.
    search: 질의들 → 질의 행렬 Q와 W를 곱해 점수 → 질의마다 상위 k개.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75, stem: bool = True, query_tf: str = "raw"):
        if query_tf not in QUERY_TF_MODES:
            raise ValueError(f"query_tf는 {QUERY_TF_MODES} 중 하나여야 함: {query_tf!r}")
        self.k1 = k1              # tf 포화 정도: 클수록 같은 단어가 여러 번 나올 때 점수가 더 오래 오른다
        self.b = b                # 길이 보정 정도: 0이면 보정 없음, 1이면 길이에 정비례해서 깎는다
        self.stem = stem
        self.query_tf = query_tf

    def _analyze(self, text: str) -> list[str]:
        return tokenize(text, stem=self.stem)

    def fit(self, docs: list[str]) -> "BM25":
        # [1] 단어 세기: 단어장(vocabulary_) + tf 행렬 [문서 수 × V] (0이 아닌 칸만 저장하는 희소 행렬)
        self.vectorizer = CountVectorizer(analyzer=self._analyze, dtype=np.float32)
        tf = self.vectorizer.fit_transform(docs).tocsr()
        n_docs = tf.shape[0]

        # [2] IDF: df(t) = 단어 t가 나온 문서 수 = 열마다 0이 아닌 칸의 개수
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        # [3] 문서마다 길이 보정 값: k1 · (1 − b + b · 문서 길이 / 평균 길이)
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * doc_len / doc_len.mean())

        # [4] 0이 아닌 칸(tf.data)에만 공식 적용. rows[i] = tf.data[i]가 속한 문서 번호
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        counts = tf.data
        tf.data = (self.idf[tf.indices] * counts * (self.k1 + 1)
                   / (counts + norm[rows])).astype(np.float32)
        self.weights = tf                  # W [문서 수 × V]
        self._weights_t = tf.T.tocsr()     # Wᵀ [V × 문서 수]: search에서 매번 전치하지 않도록 미리 만든다
        return self

    def _query_matrix(self, queries: list[str]):
        """질의들 → Q [질의 수 × V]. 단어장에 없는 단어(상품 문서에 한 번도 안 나온 단어)는 버려진다."""
        q = self.vectorizer.transform(queries).tocsr()   # 칸 값 = 질의 안에서 그 단어가 나온 횟수
        if self.query_tf == "log":
            q.data = np.log1p(q.data)
        elif self.query_tf == "binary":
            q.data = np.ones_like(q.data)
        return q

    def search(self, queries: list[str], k: int, batch_size: int = 250) -> tuple[np.ndarray, np.ndarray]:
        """질의마다 점수 상위 k개의 (문서 행 번호, 점수). 둘 다 [질의 수 × k], 점수 내림차순.

        점수표 [질의 수 × 문서 수]는 밀집 행렬이라 2만 질의를 한꺼번에 만들면 메모리가 부족하다
        → batch_size개씩 계산하고 상위 k개만 남긴다 (250개 묶음 ≈ 최대 200MB).
        """
        all_indices, all_scores = [], []
        for start in range(0, len(queries), batch_size):
            q = self._query_matrix(queries[start:start + batch_size])
            scores = (q @ self._weights_t).toarray()     # [묶음 크기 × 문서 수]
            indices, values = top_k(scores, k)
            all_indices.append(indices)
            all_scores.append(values)
        return np.vstack(all_indices), np.vstack(all_scores)
