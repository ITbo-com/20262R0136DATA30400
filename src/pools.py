"""후보 풀: 어떤 상품을 검색 결과로 낼 수 있는지 (train 정답 제외 가정).

[문제지] TODO 함수 2개를 채운다. 확인: python -m pytest tests/test_pools.py
"""
import numpy as np


def pool_mask(n_items: int, excluded_idx) -> np.ndarray:
    """길이 n_items의 bool 배열. 제외할 위치만 False.

    할 일: np.ones(n_items, dtype=bool)를 만들고 excluded_idx 위치를 False로.
    힌트: excluded_idx가 set일 수도 있으니 np.asarray(list(excluded_idx), dtype=np.int64)로 바꿔 인덱싱한다.
    """
    raise NotImplementedError("TODO: pool_mask")


def masked_topk(scores: np.ndarray, mask: np.ndarray | None, k: int) -> tuple[np.ndarray, np.ndarray]:
    """scores [n_q, n_items]에서 행마다 상위 k개의 (위치, 점수)를 점수 내림차순으로. mask=False는 제외.

    할 일:
      1. mask가 있으면 mask=False 칸의 점수를 -np.inf로 (np.where(mask[None, :], scores, -np.inf)).
      2. np.argpartition(-scores, k - 1, axis=1)[:, :k]로 상위 k개 위치만 고른다 (순서는 뒤죽박죽).
      3. 그 k개 점수만 np.argsort로 내림차순 정렬하고, np.take_along_axis로 위치·점수를 같은 순서로 맞춘다.
    힌트: 5만 개 전체를 argsort하면 느리다. argpartition은 'k번째까지'만 나눈다.
    """
    raise NotImplementedError("TODO: masked_topk")
