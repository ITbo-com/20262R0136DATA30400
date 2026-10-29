"""카테고리 분류기 2개(리뷰→카테고리, 상품 메타데이터→카테고리)와 '같은 카테고리일 확률' feature.

상품 5만 개 중 카테고리를 아는 것은 train 정답 상품뿐이다. 그래서 상품 쪽도 분류기로 예측해
리뷰가 가리키는 카테고리와 상품 카테고리가 얼마나 맞는지를 LTR feature로 쓴다.

[문제지] TODO 3곳을 채운다. 확인: python -m pytest tests/test_category.py
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class CategoryClassifier:
    """TF-IDF(1~2gram) + 로지스틱 회귀. predict_proba는 taxonomy 순서의 [n, C] 확률."""

    def __init__(self, taxonomy: list[str], max_features: int = 50000, C: float = 10.0, max_iter: int = 200):
        self.taxonomy = taxonomy
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2,
                                          max_features=max_features, dtype=np.float32)
        self.model = LogisticRegression(C=C, max_iter=max_iter)

    def fit(self, texts: list[str], labels: list[str]) -> "CategoryClassifier":
        self.model.fit(self.vectorizer.fit_transform(texts), labels)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """[n, len(taxonomy)] 확률. 열 순서는 self.taxonomy 순서.

        할 일:
          1. proba = self.model.predict_proba(self.vectorizer.transform(texts))  → 열 순서는 self.model.classes_
          2. 0으로 채운 [n, len(taxonomy)] 배열을 만들고, classes_의 각 카테고리를 taxonomy 위치 열에 넣는다.
        왜? 리뷰 분류기와 상품 분류기의 classes_가 다를 수 있다(학습 데이터에 없던 카테고리).
            두 확률을 곱하려면 열 순서가 같아야 한다.
        """
        raise NotImplementedError("TODO: CategoryClassifier.predict_proba")


def top_level_matrix(taxonomy: list[str]) -> np.ndarray:
    """[C, T] 0/1 행렬 (카테고리 c의 최상위 분류가 t면 1). 확률 @ 행렬 = 최상위 분류 확률.

    할 일: 최상위 분류 = c.split(" > ")[0]. 정렬된 최상위 분류 목록 tops를 만들고 m[i, tops.index(top)] = 1.
    확인: ["A > x", "A > y", "B > z"] → [[1,0],[1,0],[0,1]]
    """
    raise NotImplementedError("TODO: top_level_matrix")


def category_features(q_proba: np.ndarray, i_proba: np.ndarray, top: np.ndarray,
                      q_rows: np.ndarray, i_cols: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """쌍마다 [같은 카테고리 확률, 같은 최상위 분류 확률, argmax 일치]. q_rows·i_cols는 쌍별 위치.

    할 일 (쌍 (q_rows[n], i_cols[n])마다, pq = q_proba[q_rows], pi = i_proba[i_cols]):
      0열: Σ_c pq·pi                       (두 분류기가 같은 카테고리를 고를 확률)
      1열: Σ_t (pq @ top)·(pi @ top)       (같은 최상위 분류일 확률)
      2열: pq.argmax == pi.argmax          (1위 카테고리가 같은지, 0/1)
    힌트: 쌍이 100만 개면 [100만, 500] 행렬은 2GB다 → chunk개씩 나눠 계산한다.
    """
    raise NotImplementedError("TODO: category_features")
