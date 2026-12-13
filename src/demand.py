"""일대일 보정: 여러 질의가 탐내는 상품은 점수를 깎고, 아무도 안 찾는 상품은 올린다.

train 정답 20,000개가 모두 다른 상품 → 상품 하나의 주인은 거의 한 질의뿐이다. 질의마다 따로 채점하면 이 정보를 못 쓴다.
  표(q, i)  = softmax(min-max 점수 / TEMPERATURE)        질의마다 표 1장을 상위 DEPTH개 상품에 나눠 준다
  인기(i)   = 모든 질의에게 받은 표의 합                  "이 상품을 원하는 질의가 몇 개쯤인가" (정답은 쓰지 않는다)
  새 점수   = min-max 점수 − strength × log(인기)
같은 계열: inverted softmax (QB-Norm, Bogolin 외 CVPR 2022). strength를 온도와 따로 두는 것은 우리 방식이다.
"""
import numpy as np

from src.fusion import Run
from src.rerank import minmax_rows

DEPTH = 100         # 투표에 쓰는 등수 (50~300에서 결과가 비슷했다). 보정은 받은 후보 전부에 한다
TEMPERATURE = 0.15  # 작을수록 표가 1등에 몰린다 (0.1~0.3에서 최고점이 비슷했다 → 조정하지 않는다)
FLOOR = 1e-3        # 표를 거의 못 받은 상품의 인기 바닥값: log(0) 방지용


def _top_minmax(rows: np.ndarray, scores: np.ndarray, depth: int) -> Run:
    """입력 검사 → 상위 depth개만 남기고 점수를 질의마다 0~1로."""
    if rows.shape != scores.shape or rows.ndim != 2:
        raise ValueError(f"rows {rows.shape}, scores {scores.shape}: 같은 [질의 수 × 깊이] 모양이어야 함")
    if not np.isfinite(scores).all():
        raise ValueError("점수에 NaN이나 무한대가 있음")
    if (np.diff(scores, axis=1) > 0).any():
        raise ValueError("점수가 1등부터 내림차순이 아님 → 상위 depth개를 자를 수 없음")
    return rows[:, :depth], minmax_rows(scores[:, :depth])


def item_demand(runs: list[Run], n_items: int, temperature: float = TEMPERATURE, depth: int = DEPTH,
                extra: list[np.ndarray] | None = None) -> np.ndarray:
    """순위표들의 모든 질의가 투표한 상품별 인기 [상품 수]. 합 = 투표한 질의 수.

    상위 depth개 점수가 모두 같은 질의는 투표하지 않는다: 맞는 단어가 없어 순서가 행 번호 순일 뿐이다.
    extra: 순위표마다 표를 나누기 전에 더할 점수 (src.time_signal의 시각 점수 × 세기). 자른 뒤의 rows와 같은 모양·순서.
    """
    if extra is not None and len(extra) != len(runs):
        raise ValueError(f"extra {len(extra)}개, 순위표 {len(runs)}개: 개수가 같아야 함")
    demand = np.zeros(n_items)
    for i, run in enumerate(runs):
        rows, scores = _top_minmax(*run, depth)
        voters = scores[:, 0] > 0                                   # min-max 1등이 0 = 점수가 모두 같음
        logits = scores / temperature
        if extra is not None:
            if extra[i].shape != rows.shape or not np.isfinite(extra[i]).all():
                raise ValueError(f"extra {extra[i].shape}: 상위 {depth}개로 자른 rows {rows.shape}와 같은 모양이고 NaN이 없어야 함")
            logits = logits + extra[i]
        votes = np.exp(logits[voters])
        votes /= votes.sum(axis=1, keepdims=True)
        demand += np.bincount(rows[voters].ravel(), weights=votes.ravel(), minlength=n_items)
    return demand


def apply_demand(rows: np.ndarray, scores: np.ndarray, demand: np.ndarray, strength: float,
                 bonus: np.ndarray | None = None) -> Run:
    """받은 후보 전부를 새 점수로 다시 줄 세운 순위표. 동점이면 원래 순위가 높은 쪽이 앞 (strength 0 = 원래 순서).

    몇 개까지 볼지는 순위표를 만드는 쪽이 정한다 (scripts.demand_tune.load_base: 재순위화는 K개, 하이브리드는 DEPTH개).
    bonus: 0~1로 맞춘 점수에 더할 값 (src.review_doc의 오른 점수 × 세기). rows와 같은 모양·순서.
    """
    if strength < 0:
        raise ValueError(f"strength는 0 이상: {strength}")
    rows, scaled = _top_minmax(rows, scores, rows.shape[1])
    if bonus is not None:
        if bonus.shape != rows.shape or not np.isfinite(bonus).all():
            raise ValueError(f"bonus {bonus.shape}: rows {rows.shape}와 같은 모양이고 NaN이 없어야 함")
        scaled = scaled + bonus
    corrected = scaled - strength * np.log(np.maximum(demand[rows], FLOOR))
    order = np.argsort(-corrected, axis=1, kind="stable")
    return np.take_along_axis(rows, order, axis=1), np.take_along_axis(corrected, order, axis=1)
