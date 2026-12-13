"""시각 신호: 질의 리뷰가 쓰인 시기와 상품의 시기가 맞는지를 점수로 바꿔 재순위화 뒤 점수에 더한다.

상품 하나의 리뷰 10개가 train 5개, test 5개로 무작위로 나뉘었다고 본다 (2026-12-13 확인: 리뷰 내용으로 확실한 짝에서
두 묶음의 시기가 전혀 안 섞이는 비율 약 1.5%, 이론 0.8%, 아무 짝이나 고르면 58%). 그래서 같은 상품이면 두 묶음의 시기가 섞인다.
  본 상품 (train 리뷰가 있음): U = "질의 리뷰가 예전 리뷰보다 먼저"인 쌍의 수 0~25. 0과 25 = 전혀 안 섞임
      점수 = log(무작위로 나눴을 때 U의 확률 / 틀린 후보에서 U의 비율)
  안 본 상품: 예전 리뷰가 없으므로 상품 설명으로 리뷰 시기를 예측한다. 차이 = 질의의 가운데 시각 − 예측 (년)
      점수 = log(맞는 상품에서 이 차이 구간의 비율 / 틀린 후보에서의 비율)
  새 점수 = 순위표 점수 + 리뷰 점수들 + WEIGHT × 시각 점수 − 일대일 보정.  인기를 셀 때도 본 상품의 점수를 쓴다 (DEMAND_WEIGHT)
점수표 2개(overlap, gap)는 scripts.time_tune이 dev에서 만든다.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from src.text import item_text
from src.utils import SEED

# ↓ dev 모의에서 고른 세기 (0.1~0.2에서 거의 같았다). Kaggle 점수를 보고 고르지 않았다
WEIGHT = 0.1
DEMAND_WEIGHT = 0.3
N_REVIEWS = 5                                  # 질의마다, 상품마다 리뷰 수
N_COUNTS = N_REVIEWS ** 2 + 1                  # U가 가질 수 있는 값 0~25
YEAR_MS = 1000 * 86400 * 365.25                # timestamp는 밀리초
GAP_EDGES = np.array([-99, -4, -3, -2, -1.25, -0.6, 0, 0.6, 1.25, 2, 3, 4, 5.5, 99])   # 차이(년) 구간의 경계
GAP_SMOOTH = 5.0                               # 구간마다 더하는 수: 거의 빈 구간의 비율이 극단으로 가지 않게
RIDGE_ALPHA = 2.0
MIN_ITEMS = 5                                  # 상품 5개 이상에 나온 단어만 쓴다 (약 26만 개)
N_FOLDS = 5


def _split_prob() -> np.ndarray:
    """리뷰 10개를 5개씩 무작위로 나눌 때 U = 0~25의 확률 (252가지를 모두 센다)."""
    counts = np.zeros(N_COUNTS)
    for chosen in combinations(range(2 * N_REVIEWS), N_REVIEWS):
        rest = np.setdiff1d(np.arange(2 * N_REVIEWS), chosen)
        counts[(np.array(chosen)[:, None] < rest[None]).sum()] += 1
    return counts / counts.sum()


SPLIT_PROB = _split_prob()


def review_times(queries: list[dict]) -> np.ndarray:
    """질의마다 리뷰 5개의 작성 시각 [질의 수 × 5] (밀리초)."""
    if any(len(q["reviews"]) != N_REVIEWS for q in queries):
        raise ValueError(f"질의마다 리뷰가 {N_REVIEWS}개여야 함 (점수표가 {N_REVIEWS}:{N_REVIEWS} 나누기용)")
    return np.array([[r["timestamp"] for r in q["reviews"]] for q in queries], dtype=np.int64)


def middle_years(times: np.ndarray) -> np.ndarray:
    """리뷰 묶음마다 가운데 시각 (년, 1970년 = 0)."""
    return np.median(times, axis=1) / YEAR_MS


def overlap_counts(query_times: np.ndarray, item_times: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """U [질의 수 × 후보 수]. rows = 질의마다 후보의 catalog 행 번호, item_times = [상품 수 × 5]."""
    counts = np.zeros(rows.shape, dtype=np.int64)
    for k in range(rows.shape[1]):             # 후보 자리마다 [질의 수 × 5 × 5]만 만들어 메모리를 아낀다
        counts[:, k] = (query_times[:, :, None] < item_times[rows[:, k]][:, None, :]).sum(axis=(1, 2))
    return counts


def log_ratio(right: np.ndarray, wrong: np.ndarray) -> np.ndarray:
    """칸마다 log(맞는 상품의 비율 / 틀린 후보의 비율). 양수 = 맞는 상품에서 더 흔한 칸."""
    return np.log(right / right.sum() / (wrong / wrong.sum()))


def overlap_table(wrong_counts: np.ndarray) -> np.ndarray:
    """U마다의 점수 [26]. wrong_counts = 틀린 후보들의 U. 질의가 먼저인지 나중인지는 구별하지 않는다 (앞뒤 평균)."""
    shares = np.bincount(wrong_counts, minlength=N_COUNTS).astype(float)
    shares = (shares + shares[::-1]) / 2
    if (shares == 0).any():
        raise ValueError("틀린 후보에서 한 번도 안 나온 U가 있음 → 점수가 무한대 (후보가 너무 적음)")
    return log_ratio(SPLIT_PROB, shares)


def gap_bins(gap: np.ndarray) -> np.ndarray:
    """차이(년) → 구간 번호. 경계 밖은 양 끝 구간."""
    return np.clip(np.digitize(gap, GAP_EDGES) - 1, 0, len(GAP_EDGES) - 2)


def gap_table(right: np.ndarray, wrong: np.ndarray) -> np.ndarray:
    """차이 구간마다의 점수. right, wrong = 맞는 상품과 틀린 후보의 (실제 가운데 시각 − 예측) 값들."""
    return log_ratio(*(np.bincount(gap_bins(gap), minlength=len(GAP_EDGES) - 1) + GAP_SMOOTH for gap in (right, wrong)))


def _item_features(catalog: list[dict]):
    """(설명의 TF-IDF [상품 수 × 단어], store 번호 [상품 수] (비어 있으면 −1))."""
    # max_features로 개수를 자르지 않는다: 경계의 동점 단어 중 무엇이 남는지가 패키지 버전마다 달라 예측이 0.3년까지 바뀌었다
    words = TfidfVectorizer(sublinear_tf=True, min_df=MIN_ITEMS, ngram_range=(1, 2))
    stores = np.array([(item.get("store") or "").strip().lower() for item in catalog])
    _, number = np.unique(stores, return_inverse=True)
    return words.fit_transform([item_text(item) for item in catalog]), np.where(stores == "", -1, number)


def _fit_predict(text, store: np.ndarray, rows: np.ndarray, years: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """rows의 시기 years로 배워 targets의 시기를 예측. 재료 = 설명의 단어 + 같은 store 상품들의 평균 시기."""
    mean = years.mean()
    known = store[rows] >= 0
    size = max(int(store.max()) + 1, 1)         # store가 모두 비어 있어도 한 칸은 둔다
    total = np.bincount(store[rows][known], weights=years[known], minlength=size)
    count = np.bincount(store[rows][known], minlength=size)

    def store_features(items: np.ndarray, own: np.ndarray | None = None):
        has = store[items] >= 0
        t, c = np.where(has, total[store[items]], 0.0), np.where(has, count[store[items]], 0)
        if own is not None:                    # 배우는 상품은 자기 자신을 뺀 평균: 답이 재료에 섞이지 않게
            t, c = np.where(has, t - own, t), np.where(has, c - 1, c)
        return csr_matrix(np.column_stack([(t + mean) / (c + 1.0) - mean, np.log1p(c)]))   # 자료가 적으면 전체 평균 쪽으로

    model = Ridge(alpha=RIDGE_ALPHA, solver="sparse_cg")
    model.fit(hstack([text[rows], store_features(rows, years)]).tocsr(), years - mean)
    return model.predict(hstack([text[targets], store_features(targets)]).tocsr()) + mean


def predict_release(catalog: list[dict], rows: np.ndarray, years: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """리뷰가 있는 상품 rows의 가운데 시각 years로 배워, 리뷰가 없는 상품 targets의 시기(년)를 예측한다."""
    return _fit_predict(*_item_features(catalog), rows, years, targets)


def release_by_fold(catalog: list[dict], rows: np.ndarray, years: np.ndarray, n_folds: int = N_FOLDS) -> np.ndarray:
    """rows 자신의 시기를 예측 [len(rows)]. 자기 시각을 보지 않은 모델로만 예측한다 (n_folds겹)."""
    features = _item_features(catalog)
    out = np.zeros(len(rows))
    for fit, held in KFold(n_folds, shuffle=True, random_state=SEED).split(rows):
        out[held] = _fit_predict(*features, rows[fit], years[fit], rows[held])
    return out


@dataclass(frozen=True)
class TimeSignal:
    """후보마다 시각 점수를 매기는 재료. 상품 번호 = catalog 행 번호."""
    item_times: np.ndarray   # [상품 수 × 5] 예전 리뷰의 시각. 안 본 상품의 줄은 쓰지 않는다
    seen: np.ndarray         # [상품 수] 예전 리뷰가 있는가
    release: np.ndarray      # [상품 수] 예측한 시기 (년). 본 상품의 칸은 쓰지 않는다
    overlap: np.ndarray      # [26] overlap_table
    gap: np.ndarray          # [구간 수] gap_table

    def __post_init__(self):
        if len(self.overlap) != N_COUNTS or len(self.gap) != len(GAP_EDGES) - 1:
            raise ValueError(f"점수표 길이 {len(self.overlap)}, {len(self.gap)}: {N_COUNTS}, {len(GAP_EDGES) - 1}이어야 함")

    def seen_scores(self, query_times: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """본 상품의 시각 점수 [질의 수 × 후보 수]. 안 본 상품은 0 (인기 투표용)."""
        return np.where(self.seen[rows], self.overlap[overlap_counts(query_times, self.item_times, rows)], 0.0)

    def scores(self, query_times: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """모든 후보의 시각 점수 [질의 수 × 후보 수]."""
        guessed = self.gap[gap_bins(middle_years(query_times)[:, None] - self.release[rows])]
        return np.where(self.seen[rows], self.seen_scores(query_times, rows), guessed)
