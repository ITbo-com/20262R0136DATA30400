"""리뷰 정보 신호: 글과 시각 말고도 리뷰에 붙은 정보 2가지가 같은 상품의 리뷰끼리 비슷한지를 점수로 바꾼다.

정보 2가지: 도움돼요 수, 별점. 한 상품의 리뷰끼리 비슷하다 (ICC = 전체 차이 중 상품 차이의 몫, train 20,000건)
  도움돼요 0.71, 별점 0.18 (참고: 작성 시각 0.84)
구매 인증(0.49)과 글 길이(0.38)는 쓰지 않는다: 넣어도 Kaggle 점수가 같았다 (2026-12-18, 둘 다 0.86927).
시각 점수(src.time_signal)의 본 상품·안 본 상품 점수를 이 정보까지 넣은 로지스틱 회귀로 바꾼다.
  본 상품 (train 리뷰가 있음): 날짜 특징 8개 + 질의 리뷰 5개와 예전 리뷰 5개가 얼마나 다른지 8개
  안 본 상품: 상품 설명과 store로 시기와 정보 2가지의 평균을 예측하고, 질의의 값과의 차이 8개
  점수 = 로그 우도비. 새 점수 = 순위표 점수 + 리뷰 점수들 + 세기 × 이 점수 (본 상품 SEEN_WEIGHT, 안 본 상품 UNSEEN_WEIGHT) − 일대일 보정
계수 2벌은 scripts.meta_tune이 만든다. 인기를 셀 때는 지금처럼 시각만 쓴다.
"""
from dataclasses import dataclass

import numpy as np

from src.time_signal import DATE_FEATURES, N_REVIEWS, TimeSignal, gap_bins, middle_years

# ↓ dev 모의에서 고른 세기 (2026-12-16)
SEEN_WEIGHT = 0.1
UNSEEN_WEIGHT = 0.15
META_NAMES = ("helpful_vote", "rating")
PAIR_FEATURES = 8    # 평균 차이 2 + 도움돼요 평균 차이의 제곱 1 + 퍼짐 차이 2 + 도움돼요 정렬·최대·최소 3
GUESS_FEATURES = 8   # 시기 3 + 평균 차이 2 + 그 제곱 2 + 시기 차이 × 도움돼요 차이 1
CHUNK = 2000   # 한 번에 계산할 질의 수: 후보 200개면 특징만 51MB


def review_meta(queries: list[dict]) -> np.ndarray:
    """질의마다 리뷰 5개의 정보 [질의 수 × 5 × 2] (순서 = META_NAMES). 개수는 log(1 + x)."""
    if any(len(q["reviews"]) != N_REVIEWS for q in queries):
        raise ValueError(f"질의마다 리뷰가 {N_REVIEWS}개여야 함")
    return np.array([[[np.log1p(r["helpful_vote"]), r["rating"]] for r in q["reviews"]] for q in queries], dtype=float)


def pair_features(query_meta: np.ndarray, item_meta: np.ndarray) -> np.ndarray:
    """질의 리뷰 [Q × 5 × 2]와 후보의 예전 리뷰 [Q × K × 5 × 2]가 얼마나 다른지 [Q × K × PAIR_FEATURES]. 모두 0 = 똑같음."""
    asked = query_meta[:, None]
    mean = np.abs(asked.mean(axis=-2) - item_meta.mean(axis=-2))
    spread = np.abs(asked.std(axis=-2) - item_meta.std(axis=-2))
    votes, past = np.sort(asked[..., 0], axis=-1), np.sort(item_meta[..., 0], axis=-1)   # 가장 강한 정보인 도움돼요는 더 자세히 본다
    return np.concatenate([
        mean, mean[..., :1] ** 2, spread,
        np.abs(votes - past).mean(axis=-1, keepdims=True),                               # 작은 것부터 짝지은 차이
        np.abs(votes[..., -1:] - past[..., -1:]), np.abs(votes[..., :1] - past[..., :1])], axis=-1)   # 최댓값, 최솟값의 차이


def guess_features(gap: np.ndarray, query_times: np.ndarray, query_meta: np.ndarray, release: np.ndarray,
                   guessed: np.ndarray) -> np.ndarray:
    """질의의 실제 값과 후보의 예측값의 차이 [Q × K × GUESS_FEATURES].

    gap = 시기 차이의 점수표, release [Q × K] = 후보의 예측 시기(년), guessed [Q × K × 2] = 후보의 정보 평균의 예측
    """
    years = (middle_years(query_times)[:, None] - release)[..., None]
    meta = query_meta.mean(axis=1)[:, None] - guessed
    # 마지막 곱: 오래된 리뷰일수록 도움돼요를 많이 받으므로 두 차이를 함께 본다
    return np.concatenate([gap[gap_bins(years)], years, years ** 2, meta, meta ** 2, years * meta[..., :1]], axis=-1)


@dataclass(frozen=True)
class MetaSignal:
    """후보마다 시각 + 리뷰 정보 점수를 매기는 재료. 상품 번호 = catalog 행 번호."""
    time: TimeSignal
    item_meta: np.ndarray        # [상품 수 × 5 × 2] 예전 리뷰의 정보. 안 본 상품의 줄은 쓰지 않는다
    guessed: np.ndarray          # [상품 수 × 2] 예측한 정보 평균. 본 상품의 줄은 쓰지 않는다
    seen_weights: np.ndarray     # [DATE_FEATURES + PAIR_FEATURES + 1] 마지막 = 상수
    unseen_weights: np.ndarray   # [GUESS_FEATURES + 1]

    def __post_init__(self):
        sizes, want = (len(self.seen_weights), len(self.unseen_weights)), (DATE_FEATURES + PAIR_FEATURES + 1, GUESS_FEATURES + 1)
        if sizes != want:
            raise ValueError(f"계수의 길이 {sizes}: {want}이어야 함")

    def seen_features(self, query_times: np.ndarray, query_meta: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """본 상품의 특징 [질의 수 × 후보 수 × 16]. 안 본 상품의 칸은 뜻이 없다."""
        return np.concatenate([self.time.date_features(query_times, rows), pair_features(query_meta, self.item_meta[rows])], axis=-1)

    def bonus(self, query_times: np.ndarray, query_meta: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """후보마다 최종 점수에 더할 값 = 세기 × 로그 우도비 [질의 수 × 후보 수]."""
        out = np.zeros(rows.shape)
        for start in range(0, len(rows), CHUNK):
            part = slice(start, start + CHUNK)
            times, meta, items = query_times[part], query_meta[part], rows[part]
            known = self.seen_features(times, meta, items) @ self.seen_weights[:-1] + self.seen_weights[-1]
            guess = guess_features(self.time.gap, times, meta, self.time.release[items], self.guessed[items])
            guess = guess @ self.unseen_weights[:-1] + self.unseen_weights[-1]
            out[part] = np.where(self.time.seen[items], SEEN_WEIGHT * known, UNSEEN_WEIGHT * guess)
        return out
