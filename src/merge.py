"""[7] 두 목록 합치기: train 상품 목록(test_seen)과 새 상품 목록(test)을 하나의 상위 10개로 만든다.

test 정답의 약 절반은 train 상품, 나머지는 train 밖 상품이다. 두 목록의 후보 풀은 서로 여집합이라 겹치지 않는다.
- fixed:   train 목록 상위 n_seen개 + 새 목록 상위 k − n_seen개 (가장 단순한 기준선)
- mixture: 목록마다 softmax(점수/T) = "정답이 이 목록에 있다면, 이 상품일 확률".
           여기에 사전확률 π(train) / 1 − π(새 상품)를 곱한 값이 큰 순서. 질의마다 확신이 큰 쪽에 칸을 더 준다.
- offset:  train 목록 점수에 δ를 더해 점수 그대로 합친다 (암기로 부풀려진 train 목록 점수를 δ로 보정).

[문제지] TODO 4곳을 채운다. 보조 함수(_top_k, _concat, _log_softmax)와 offset_merge는 채워져 있으니 예시로 본다.
확인: python -m pytest tests/test_merge.py
"""
import numpy as np

from src.runs import Run
from src.utils import TOP_K


def _top_k(query_ids: list[str], idx: np.ndarray, scores: np.ndarray, k: int) -> Run:
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]  # 같은 점수면 앞에 놓인 train 목록이 먼저
    return Run(query_ids, np.take_along_axis(idx, order, 1), np.take_along_axis(scores, order, 1).astype(np.float32))


def _concat(new: Run, seen: Run, new_scores: np.ndarray, seen_scores: np.ndarray, k: int) -> Run:
    if new.query_ids != seen.query_ids:
        raise ValueError("두 목록의 질의 순서가 다름")
    return _top_k(new.query_ids, np.hstack([seen.item_idx, new.item_idx]), np.hstack([seen_scores, new_scores]), k)


def _log_softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    z = scores.astype(np.float64) / temperature
    z -= z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def fixed_merge(new: Run, seen: Run, n_seen: int, k: int = TOP_K) -> Run:
    """train 목록 상위 n_seen개 + 새 목록 상위 k − n_seen개.

    할 일:
      1. idx = 질의마다 [seen 상위 n_seen개, new 상위 k − n_seen개]를 이어 붙인 [n_q, k] 배열 (np.hstack).
      2. 순서 점수 = −(각 목록 안에서의 순위). 예: n_seen=2, k=5 → [0, −1, 0, −1, −2]
         (두 목록이 번갈아 놓이게. Recall@10에는 순서가 영향 없다)
      3. _top_k(new.query_ids, idx, 순서 점수를 질의 수만큼 복제한 배열, k)로 정렬해 돌려준다.
    확인: 같은 순위면 train 목록이 먼저 온다(_top_k가 stable 정렬, idx에서 seen이 앞).
    """
    raise NotImplementedError("TODO: fixed_merge")


def mixture_merge(new: Run, seen: Run, prior_seen: float, temperature: float, k: int = TOP_K) -> Run:
    """P(상품) = P(정답이 그 목록에 있음) × P(그 상품 | 정답이 그 목록에 있음) 순으로 k개.

    할 일:
      1. log π = log(prior_seen), log(1 − π) = log(1 − prior_seen).
         π가 0이나 1이면 log 0 = −∞가 되도록 둔다 (np.errstate(divide="ignore") 안에서 np.log).
      2. 목록마다 _log_softmax(점수, temperature)를 구해 각자의 log 사전확률을 더한다.
      3. _concat(new, seen, 새 목록 점수, train 목록 점수, k)로 합친다.
    확인: prior_seen이 1에 가까우면 train 목록만, 0에 가까우면 새 목록만 남는다.
    생각해 볼 것: softmax를 목록 *안에서만* 계산하면, train 목록 점수가 통째로 부풀려진 것이 왜 상쇄되는가?
    """
    raise NotImplementedError("TODO: mixture_merge")


def offset_merge(new: Run, seen: Run, offset: float, k: int = TOP_K) -> Run:
    return _concat(new, seen, new.scores.astype(np.float64), seen.scores.astype(np.float64) + offset, k)


def calibrate_offset(new: Run, seen: Run, target_share: float) -> float:
    """top-1이 train 목록에서 나오는 질의 비율이 target_share가 되는 δ.

    할 일:
      1. 질의마다 차이 d = 새 목록 1등 점수 − train 목록 1등 점수 (scores[:, 0]).
      2. train 1등 + δ > 새 1등 ⇔ δ > d 이므로, δ = d의 target_share 분위수 (np.quantile). float로 돌려준다.
    확인: offset_merge(new, seen, δ)의 top-1 중 train 목록 비율이 target_share가 된다(seen_share로 확인).
    """
    raise NotImplementedError("TODO: calibrate_offset")


def fit_temperature(scores: np.ndarray, labels: np.ndarray, grid) -> float:
    """dev 최종 점수로, 정답의 평균 −log softmax(점수/T)가 가장 작은 T를 grid에서 고른다.

    할 일:
      1. has_gold = 정답이 후보 안에 있는 질의 (labels.any(axis=1)). 없는 질의는 빼고 계산한다.
      2. T마다 nll = −_log_softmax(scores[has_gold], T)[labels[has_gold]].mean()
      3. nll이 가장 작은 T를 float로 돌려준다.
    확인: 1등이 늘 정답이면 작은 T(뾰족한 분포), 정답 위치가 제멋대로면 큰 T(평평한 분포)가 골라진다.
    """
    raise NotImplementedError("TODO: fit_temperature")


def seen_share(merged: Run, seen: Run) -> tuple[float, float]:
    """(top-1이 train 목록에서 온 질의 비율, 상위 k개 중 train 목록 상품의 평균 개수) — 진단용."""
    in_seen = np.array([np.isin(m, s) for m, s in zip(merged.item_idx, seen.item_idx)])
    return float(in_seen[:, 0].mean()), float(in_seen.sum(axis=1).mean())
