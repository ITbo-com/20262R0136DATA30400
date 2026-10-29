"""1:1 경쟁 보정 (dual-softmax).

한 상품은 한 질의의 정답일 뿐이다(train 정답 2만 개가 모두 다름). 어떤 상품이 다른 질의에 훨씬 더 잘
맞으면, 이 질의에서는 그 상품의 순위를 낮춘다.
s'(q,i) = s(q,i)/τ − λ · log Σ_{q'} exp(s(q',i)/τ)   (합은 상품 i를 후보로 가진 모든 질의 q')

[문제지] TODO 1곳을 채운다. 확인: python -m pytest tests/test_postprocess.py
"""
import numpy as np


def dual_softmax(item_idx: np.ndarray, scores: np.ndarray, tau: float, lam: float) -> np.ndarray:
    """item_idx·scores [n_q, k] → 보정 점수 [n_q, k] (float32).

    할 일:
      1. z = scores / tau (float64로 계산)
      2. 상품별로 그 상품이 나온 모든 칸의 z에 대해 log-sum-exp를 구한다.
         힌트: np.unique(item_idx.ravel(), return_inverse=True)로 상품 번호를 0..U-1로 바꾸고,
              np.maximum.at / np.add.at으로 상품별 최댓값과 Σexp(z − 최댓값)를 모은다 (exp가 넘치지 않게).
      3. 결과 = z − lam · (각 칸 상품의 log-sum-exp)
    확인: lam=0이면 순서가 그대로여야 한다.
    """
    raise NotImplementedError("TODO: dual_softmax")
