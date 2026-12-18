import numpy as np
import pytest

from src.meta_signal import (GUESS_FEATURES, META_NAMES, PAIR_FEATURES, SEEN_WEIGHT, UNSEEN_WEIGHT, MetaSignal, guess_features,
                             pair_features, review_meta)
from src.time_signal import DATE_FEATURES, predict_values, values_by_fold
from tests.test_time_signal import CATALOG, QUERY_TIMES, YEARS, signal


def review(helpful=0, verified=True, rating=5.0, text=""):
    return {"helpful_vote": helpful, "verified_purchase": verified, "rating": rating, "text": text, "timestamp": 0}


def test_review_meta_reads_helpful_votes_and_rating():
    reviews = [review(helpful=3, rating=2.0)] + [review()] * 4
    meta = review_meta([{"query_id": "Q", "reviews": reviews}])
    assert META_NAMES == ("helpful_vote", "rating") and meta.shape == (1, 5, 2)
    assert meta[0, 0] == pytest.approx([np.log(4), 2.0])                     # 개수는 log(1 + x): 큰 값 하나가 지배하지 않게
    assert meta[0, 1] == pytest.approx([0.0, 5.0])


def test_review_meta_ignores_verified_purchase_and_text_length():
    # 2026-12-18: 두 정보를 빼도 Kaggle 점수가 같아서(0.86927) 쓰지 않는다
    plain = [review(helpful=3, rating=2.0)] * 5
    other = [review(helpful=3, rating=2.0, verified=False, text="abcdefg")] * 5
    assert (review_meta([{"query_id": "Q", "reviews": plain}]) == review_meta([{"query_id": "Q", "reviews": other}])).all()


def test_review_meta_rejects_queries_without_five_reviews():
    with pytest.raises(ValueError):
        review_meta([{"query_id": "Q", "reviews": [review()] * 4}])


def bundle(helpful, rating=5.0):
    """리뷰 5개의 정보 [5 × 2]. 도움돼요만 리뷰마다 다르다."""
    return np.column_stack([helpful, np.full(5, rating)])


def test_pair_features_are_zero_for_the_same_bundle_in_any_order():
    asked = bundle([0.0, 1.0, 2.0, 3.0, 4.0])
    features = pair_features(asked[None], asked[::-1][None, None])
    assert features.shape == (1, 1, PAIR_FEATURES) and features == pytest.approx(0)


def test_pair_features_measure_how_different_two_bundles_are():
    asked, past = bundle([0.0, 1.0, 2.0, 3.0, 4.0]), bundle([2.0] * 5, rating=3.0)
    features = pair_features(asked[None], past[None, None])[0, 0]
    assert features[:2] == pytest.approx([0.0, 2.0])                         # 평균의 차이: 도움돼요, 별점
    assert features[2] == pytest.approx(0.0)                                 # 도움돼요 평균 차이의 제곱
    assert features[3:5] == pytest.approx([np.sqrt(2), 0.0])                 # 퍼진 정도의 차이
    assert features[5:] == pytest.approx([1.2, 2.0, 2.0])                    # 도움돼요: 정렬해 짝지은 차이, 최댓값·최솟값의 차이


def test_guess_features_compare_the_query_with_the_predicted_item():
    time = signal()                                                          # 상품 2의 예측 시기 2020년, 3은 2010년
    asked = bundle([1.0] * 5, rating=4.0)[None]
    guessed = np.zeros((4, 2))
    guessed[2] = [0.5, 5.0]
    rows = np.array([[2, 3]])
    features = guess_features(time.gap, QUERY_TIMES, asked, time.release[rows], guessed[rows])
    assert features.shape == (1, 2, GUESS_FEATURES)
    assert features[0, 0] == pytest.approx([0.5, 0.5, 0.25,                  # 시기 차이의 점수표 값, 차이(년), 제곱
                                            0.5, -1.0, 0.25, 1.0,        # 평균의 차이 2개, 제곱 2개
                                            0.25])                           # 시기 차이 × 도움돼요 차이 (오래된 리뷰일수록 많이 받는다)
    assert features[0, 1, :3] == pytest.approx([-2.0, 10.5, 110.25])


def meta_signal(seen_weights=None, unseen_weights=None):
    item_meta = np.zeros((4, 5, 2))
    item_meta[0], item_meta[1] = bundle([9.0] * 5), bundle([1.0] * 5)
    if seen_weights is None:
        seen_weights = np.zeros(DATE_FEATURES + PAIR_FEATURES + 1)
    if unseen_weights is None:
        unseen_weights = np.zeros(GUESS_FEATURES + 1)
    return MetaSignal(signal(), item_meta, np.zeros((4, 2)), seen_weights, unseen_weights)


def test_bonus_uses_the_past_reviews_of_seen_items_and_the_predictions_for_the_rest():
    seen_weights, unseen_weights = np.zeros(DATE_FEATURES + PAIR_FEATURES + 1), np.zeros(GUESS_FEATURES + 1)
    seen_weights[[0, DATE_FEATURES, -1]] = 1.0, -1.0, 0.5                    # U의 점수 − 도움돼요 평균 차이 + 상수
    unseen_weights[[0, -1]] = 2.0, 0.25                                      # 2 × 시기 점수표 값 + 상수
    rows = np.array([[3, 2, 1, 0]])
    bonus = meta_signal(seen_weights, unseen_weights).bonus(QUERY_TIMES, bundle([1.0] * 5)[None], rows)
    want = [UNSEEN_WEIGHT * -3.75, UNSEEN_WEIGHT * 1.25, SEEN_WEIGHT * 2.0, SEEN_WEIGHT * -11.5]
    assert bonus[0] == pytest.approx(want)


def test_bonus_does_not_depend_on_how_many_queries_are_scored_at_once(monkeypatch):
    # 질의를 나눠 계산해 메모리를 아낀다: 나누는 크기가 값을 바꾸면 안 된다
    rng = np.random.default_rng(0)
    made = meta_signal(rng.normal(size=DATE_FEATURES + PAIR_FEATURES + 1), rng.normal(size=GUESS_FEATURES + 1))
    times, meta = np.repeat(QUERY_TIMES, 3, axis=0), rng.normal(size=(3, 5, 2))
    rows = np.array([[3, 2, 1, 0], [0, 1, 2, 3], [1, 3, 0, 2]])
    whole = made.bonus(times, meta, rows)
    monkeypatch.setattr("src.meta_signal.CHUNK", 2)
    assert whole.shape == rows.shape and made.bonus(times, meta, rows) == pytest.approx(whole)


def test_meta_signal_rejects_weights_of_the_wrong_size():
    for name, size in (("seen_weights", DATE_FEATURES + PAIR_FEATURES), ("unseen_weights", GUESS_FEATURES)):
        with pytest.raises(ValueError):
            meta_signal(**{name: np.zeros(size)})


def test_predict_values_predicts_each_column_on_its_own():
    values = np.column_stack([YEARS, -YEARS])
    both = predict_values(CATALOG, np.arange(6), values, np.array([6, 7]))
    alone = predict_values(CATALOG, np.arange(6), values[:, 1:], np.array([6, 7]))
    assert both.shape == (2, 2) and both[:, 1] == pytest.approx(alone[:, 0])
    assert both[0, 0] < both[1, 0] and both[0, 1] > both[1, 1]


def test_values_by_fold_never_uses_the_items_own_values():
    values = np.column_stack([YEARS, YEARS])
    moved = values.copy()
    moved[0, 1] += 500
    before, after = (values_by_fold(CATALOG, np.arange(6), v, n_folds=3) for v in (values, moved))
    assert after[0] == pytest.approx(before[0]) and after[:, 0] == pytest.approx(before[:, 0])
    assert not np.allclose(after[1:, 1], before[1:, 1])
