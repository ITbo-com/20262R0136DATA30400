"""순위표 합치기 (하이브리드 검색): 가중 RRF(등수 기반)와 CC(질의별 min-max 정규화 점수의 가중합).

순위표(run) = (rows, scores): 둘 다 [질의 수 × 깊이], 1등부터. rows = catalog 행 번호, scores = 원래 점수.
"""
from typing import Callable

import numpy as np

from src.retrieval import top_k

Run = tuple[np.ndarray, np.ndarray]
METHODS = ("rrf", "cc")


def _normalized_weights(runs: list[Run], weights: list[float], top: int, n_items: int) -> np.ndarray:
    """입력 검사 + 가중치 합을 1로 맞춤 (비율만 의미가 있으므로 모든 가중치에 같은 수를 곱해도 결과가 같다)."""
    if not runs or len(runs) != len(weights):
        raise ValueError(f"순위표 {len(runs)}개, 가중치 {len(weights)}개: 1개 이상이고 개수가 같아야 함")
    w = np.asarray(weights, dtype=np.float64)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"가중치는 0 이상이고 합이 0보다 커야 함: {weights}")
    if not 1 <= top <= n_items:
        raise ValueError(f"top은 1 이상 상품 수({n_items}) 이하여야 함: {top}")
    n_queries = {rows.shape[0] for rows, _ in runs}
    if len(n_queries) != 1:
        raise ValueError(f"순위표마다 질의 수가 다름: {sorted(n_queries)}")
    return w / w.sum()


def _fuse(runs: list[Run], weights: list[float], top: int, n_items: int,
          share: Callable[[np.ndarray, np.ndarray], np.ndarray], batch_size: int) -> Run:
    """공통 뼈대: 질의 묶음마다 0으로 채운 점수판 [묶음 × 상품 수]에 순위표별 (가중치 × 몫)을 더한 뒤 상위 top개.

    share(rows, scores) → rows와 같은 모양의 몫. 두 방법은 이 "몫 계산"만 다르다.
    점수판은 float64 (250 × 50,000 × 8바이트 = 100MB): 반올림 때문에 생기는 가짜 동점을 피한다.
    """
    w = _normalized_weights(runs, weights, top, n_items)
    n_queries = runs[0][0].shape[0]
    all_rows, all_scores = [], []
    for start in range(0, n_queries, batch_size):
        end = min(start + batch_size, n_queries)
        board = np.zeros((end - start, n_items))
        line = np.arange(end - start)[:, None]        # 질의 줄 번호 (rows와 같은 모양으로 퍼진다)
        for (rows, scores), wi in zip(runs, w):
            if wi > 0:
                # 한 순위표 안에서 한 질의의 상품은 서로 다르다 → 칸이 겹치지 않아 += 로 충분
                board[line, rows[start:end]] += wi * share(rows[start:end], scores[start:end])
        indices, values = top_k(board, top)
        all_rows.append(indices)
        all_scores.append(values)
    return np.vstack(all_rows), np.vstack(all_scores)


def rrf(runs: list[Run], weights: list[float], k: float, top: int, n_items: int, batch_size: int = 250) -> Run:
    """가중 RRF (Cormack 외 2009): 상품 점수 = Σ w / (k + 등수). 순위표에 없는 상품의 몫은 0.

    k가 작을수록 맨 위 등수를 강하게 믿고, 클수록 양쪽에 모두 나온 상품이 유리하다 (합의 효과).
    """
    if k is None or k < 0:
        raise ValueError(f"k는 0 이상의 수여야 함: {k}")

    def share(rows: np.ndarray, scores: np.ndarray) -> np.ndarray:
        ranks = np.arange(1, rows.shape[1] + 1, dtype=np.float64)   # 1등, 2등, ...
        return np.broadcast_to(1.0 / (k + ranks), rows.shape)

    return _fuse(runs, weights, top, n_items, share, batch_size)


def convex(runs: list[Run], weights: list[float], top: int, n_items: int, batch_size: int = 250) -> Run:
    """CC: 상품 점수 = Σ w × (점수 − 최소) / (최대 − 최소).

    최소·최대 = 그 질의의 그 순위표 안 점수 → 1등 1, 꼴찌 0. 최대 = 최소이면 그 순위표의 몫은 모두 0.
    RRF와 달리 점수 간격(1등이 2등보다 얼마나 확실한지)을 쓴다.
    """
    def share(rows: np.ndarray, scores: np.ndarray) -> np.ndarray:
        s = scores.astype(np.float64)
        low = s.min(axis=1, keepdims=True)
        span = s.max(axis=1, keepdims=True) - low
        return np.divide(s - low, span, out=np.zeros_like(s), where=span > 0)

    return _fuse(runs, weights, top, n_items, share, batch_size)


def fuse_pair(bm25_run: Run, dense_run: Run, method: str, alpha: float, k: float | None,
              top: int, n_items: int) -> Run:
    """BM25 + Dense 두 순위표 합치기. α = Dense 비중 (w_bm25 = 1 − α, w_dense = α). CC는 k를 쓰지 않는다."""
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha는 0~1: {alpha}")
    runs, weights = [bm25_run, dense_run], [1 - alpha, alpha]
    if method == "rrf":
        return rrf(runs, weights, k, top, n_items)
    if method == "cc":
        return convex(runs, weights, top, n_items)
    raise ValueError(f"method는 {METHODS} 중 하나: {method!r}")
