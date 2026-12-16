"""상품 하나의 주인은 질의 하나뿐이라는 조건으로 최종 순위를 한 번 더 고친다 (일대일 보정의 2차).

1차 보정(src.demand)은 인기를 BM25 점수로만 센다. 리뷰·시각 점수까지 더한 최종 점수로 보면 아직 test 질의의 41%가
다른 질의와 같은 상품을 1등으로 둔다. 그래서 최종 점수로 한 번 더 따진다.
  ① 최종 점수 → 확률: "이 질의의 정답이 이 상품일 확률". 점수 차이와 등수 특징 5개의 softmax (계수는 dev 모의에서 맞춤)
  ② 질의와 상품이 서로 메시지를 주고받는다 (belief propagation)
       질의 → 상품: "나는 이 상품을 이만큼 원한다" = 확률 비 / (1 + 내 다른 후보들의 합)
       상품 → 질의: "남들이 안 가져갈 몫" = 1 / (1 + 다른 질의들이 원하는 정도의 합)
  ③ 새 점수 = log(확률) + log(남은 몫)
test 질의 전체를 함께 보는 추론(transductive)이다. 정답 라벨은 쓰지 않는다.
"""
import numpy as np

from src.fusion import Run

N_FEATURES = 5
ROUNDS = 60       # 20번이면 거의 멈춘다 (기대 R@10 차이 0.0001)
DAMPING = 0.5     # 메시지를 절반씩만 바꿔 값이 왔다 갔다 하지 않게
TINY = 1e-300     # log(0) 방지용


def match_probability(scores: np.ndarray, weights: np.ndarray, missing: float) -> np.ndarray:
    """1등부터 내림차순인 점수 [질의 수 × 후보 수] → 후보마다 정답일 확률. 줄의 합 = 1 − missing.

    missing: 정답이 후보에 아예 없을 확률 (dev에서 잰 값).
    특징: 1등과의 점수 차, log(등수), 점수 차의 제곱근, (1등만) 2등보다 앞선 정도, (1등만) 상수
    """
    if scores.ndim != 2 or not np.isfinite(scores).all() or (np.diff(scores, axis=1) > 0).any():
        raise ValueError("점수는 1등부터 내림차순이고 NaN이 없어야 함")
    if len(weights) != N_FEATURES:
        raise ValueError(f"계수 {len(weights)}개: {N_FEATURES}개여야 함")
    gap = scores - scores[:, :1]
    logits = weights[0] * gap + weights[1] * np.log1p(np.arange(scores.shape[1])) + weights[2] * np.sqrt(1e-9 - gap)
    logits[:, 0] += weights[3] * (scores[:, 0] - scores[:, 1]) + weights[4]
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    return prob / prob.sum(axis=1, keepdims=True) * (1 - missing)


def one_owner(rows: np.ndarray, prob: np.ndarray, n_items: int, missing: float) -> np.ndarray:
    """후보마다 "다른 질의가 가져가지 않을 몫" 0~1 [rows와 같은 모양]. 탐내는 다른 질의가 없으면 1."""
    odds = prob / missing                                  # 정답이 후보에 없는 경우와 비교한 비
    share = np.ones_like(odds)
    for _ in range(ROUNDS):
        held = odds * share
        want = odds / np.maximum(1 + held.sum(axis=1, keepdims=True) - held, 1e-12)      # 질의 → 상품
        total = np.bincount(rows.ravel(), weights=want.ravel(), minlength=n_items)
        others = np.maximum(total[rows] - want, 0)
        share = share ** DAMPING * (1 / (1 + others)) ** (1 - DAMPING)                    # 상품 → 질의
    return share


def settle(rows: np.ndarray, scores: np.ndarray, weights: np.ndarray, missing: float, n_items: int) -> Run:
    """최종 순위표(내림차순)를 일대일 조건으로 다시 줄 세운다. 동점이면 원래 앞선 쪽이 앞."""
    prob = match_probability(scores, weights, missing)
    settled = np.log(prob + TINY) + np.log(one_owner(rows, prob, n_items, missing))
    order = np.argsort(-settled, axis=1, kind="stable")
    return np.take_along_axis(rows, order, axis=1), np.take_along_axis(settled, order, axis=1)
