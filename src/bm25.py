"""BM25를 scipy 희소행렬로 직접 구현한다 (Lucene식 IDF).

score(q, d) = Σ_{t∈q} qtf(t) · idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
idf(t) = ln(1 + (N − df + 0.5) / (df + 0.5))

문서 쪽 항(idf × tf 부분)을 미리 [단어, 문서] 행렬로 계산해 두면,
질의 점수는 (질의 단어 횟수 벡터) × (그 행렬) 한 번의 행렬곱으로 끝난다.

[문제지] TODO 5곳을 채운다. 확인: python -m pytest tests/test_bm25.py
그다음: python -m scripts.stage_bm25 --grid → python -m scripts.stage_bm25
"""
import re

import numpy as np
import Stemmer
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from src.pools import masked_topk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STEMMER = Stemmer.Stemmer("english")


def tokenize(text: str) -> list[str]:
    """소문자 → 영숫자 토큰 → 불용어 제거 → 어간 추출 (apples → appl).

    할 일: _TOKEN_RE.findall(text.lower())에서 ENGLISH_STOP_WORDS에 없는 것만 남기고 _STEMMER.stemWords(...)
    확인: tokenize("The Apples are RED") == ["appl", "red"]
    """
    raise NotImplementedError("TODO: tokenize")


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs: list[str]) -> "BM25":
        """문서(상품 텍스트) 목록으로 색인을 만든다.

        할 일:
          1. self.vectorizer = CountVectorizer(analyzer=tokenize, dtype=np.float32)
          2. self._tf = self.vectorizer.fit_transform(docs).tocsr()   # [n_docs, V] 단어 등장 횟수
          3. self._doc_len = 문서별 토큰 수 (self._tf의 행 합)
          4. df = 단어별로 등장한 문서 수 (힌트: np.bincount(self._tf.indices, minlength=V))
          5. self.idf = ln(1 + (N − df + 0.5) / (df + 0.5))  (np.log1p 사용, float32)
          6. self._build_weights() 호출 후 self 반환
        """
        raise NotImplementedError("TODO: BM25.fit")

    def set_params(self, k1: float, b: float) -> "BM25":
        """토큰화를 다시 하지 않고 k1, b만 바꿔 가중치 행렬을 다시 만든다 (격자 탐색용)."""
        self.k1, self.b = k1, b
        self._build_weights()
        return self

    def _build_weights(self) -> None:
        """self.weights = [V, n_docs] 희소행렬, 값 = idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl)).

        할 일:
          1. tf = self._tf.tocoo() → tf.row(문서), tf.col(단어), tf.data(횟수)
          2. 문서별 norm = k1·(1 − b + b·doc_len/평균 doc_len)
          3. 0이 아닌 칸마다 w = idf[tf.col] · tf.data · (k1+1) / (tf.data + norm[tf.row])
          4. sparse.csr_matrix((w, (tf.col, tf.row)), shape=(V, n_docs))  ← 행·열을 뒤집어 [단어, 문서]
        """
        raise NotImplementedError("TODO: BM25._build_weights")

    def transform_queries(self, queries: list[str], binary: bool = False) -> sparse.csr_matrix:
        """질의 → [n_q, V] 단어 횟수 행렬. 색인에 없는 단어는 버려진다."""
        q = self.vectorizer.transform(queries).tocsr()
        if binary:
            q.data[:] = 1
        return q

    def score(self, q_matrix: sparse.csr_matrix) -> np.ndarray:
        """[n_q, n_docs] 점수 (dense ndarray).

        할 일: (q_matrix @ self.weights).toarray()
        생각해 볼 것: 이 행렬곱이 왜 수식의 Σ_t 와 같은가?
        """
        raise NotImplementedError("TODO: BM25.score")


def topk_search(bm25: BM25, q_matrix: sparse.csr_matrix, mask: np.ndarray | None, k: int,
                chunk: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """질의를 chunk개씩 나눠 점수 계산 → masked top-k. (위치 [n_q, k], 점수 [n_q, k])

    할 일: q_matrix[start:start + chunk]마다 bm25.score → masked_topk(..., mask, k), 결과를 np.vstack으로 합친다.
    힌트: 2만 질의 × 5만 상품을 한 번에 dense로 만들면 4GB다. 그래서 나눈다.
    """
    raise NotImplementedError("TODO: topk_search")
