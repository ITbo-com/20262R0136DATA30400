"""검색 공통 부품 (BM25, Dense가 함께 씀)."""
import numpy as np


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """점수표 [질의 수 × 문서 수] → 질의마다 상위 k개의 (열 번호, 점수). 둘 다 [질의 수 × k], 내림차순.

    1) argpartition: 큰 값 k개를 앞쪽 k칸에 모은다 (k개 안의 순서는 뒤죽박죽). 전체 정렬보다 훨씬 빠르다.
    2) 그 k개만 argsort로 내림차순 정렬한다.
    """
    n_docs = scores.shape[1]
    if not 1 <= k <= n_docs:
        raise ValueError(f"k는 1 이상 문서 수({n_docs}) 이하여야 함: {k}")
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(part_scores, order, axis=1)
