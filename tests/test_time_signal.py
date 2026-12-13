import itertools

import numpy as np
import pytest

from src.time_signal import (GAP_EDGES, SPLIT_PROB, YEAR_MS, TimeSignal, gap_bins, gap_table, log_ratio, middle_years,
                             overlap_counts, overlap_table, predict_release, release_by_fold, review_times)


def query(times):
    return {"query_id": "Q", "reviews": [{"text": "x", "timestamp": t} for t in times]}


def test_review_times_keeps_query_and_review_order():
    assert review_times([query([3, 1, 2, 5, 4]), query([9, 8, 7, 6, 5])]).tolist() == [[3, 1, 2, 5, 4], [9, 8, 7, 6, 5]]


def test_review_times_rejects_queries_without_five_reviews():
    with pytest.raises(ValueError):                       # 이론 확률표가 5개 : 5개 분할용이다
        review_times([query([1, 2, 3, 4])])


def test_split_prob_is_the_chance_of_each_count_when_ten_reviews_are_split_at_random():
    counts = np.zeros(26)
    for chosen in itertools.combinations(range(10), 5):   # 252가지 나누기를 직접 세기
        rest = [t for t in range(10) if t not in chosen]
        counts[sum(a < b for a in chosen for b in rest)] += 1
    assert SPLIT_PROB == pytest.approx(counts / 252)
    assert SPLIT_PROB[0] + SPLIT_PROB[25] == pytest.approx(2 / 252)


def test_overlap_counts_is_the_number_of_pairs_where_the_query_review_is_earlier():
    query_times = np.array([[1, 2, 3, 4, 5]])
    item_times = np.array([[6, 7, 8, 9, 10], [-5, -4, -3, -2, -1], [0, 2, 3, 3, 9]])
    # 상품 2: 1보다 늦은 것 4개, 2 → 3개, 3 → 1개(같은 시각은 세지 않음), 4 → 1개, 5 → 1개
    assert overlap_counts(query_times, item_times, np.array([[0, 1, 2]])).tolist() == [[25, 0, 10]]


def test_log_ratio_compares_shares_not_counts():
    assert log_ratio(np.array([0.5, 0.5]), np.array([30, 10])) == pytest.approx(np.log([0.5 / 0.75, 0.5 / 0.25]))


def test_overlap_table_is_symmetric_and_punishes_lists_that_do_not_overlap():
    wrong = np.repeat(np.arange(26), [40] + [1] * 24 + [20])      # 틀린 후보는 대부분 안 섞임 (0 또는 25)
    table = overlap_table(wrong)
    assert len(table) == 26 and table == pytest.approx(table[::-1])   # 질의가 먼저든 나중이든 같은 취급
    assert table[0] < 0 < table[12]
    assert table[0] == pytest.approx(np.log(SPLIT_PROB[0] / (30 / 84)))


def test_overlap_table_rejects_counts_that_never_happen():
    with pytest.raises(ValueError):                               # 빈칸이 있으면 log(확률 / 0) = 무한대
        overlap_table(np.array([0, 25, 12]))


def test_gap_bins_puts_everything_in_a_bin():
    assert gap_bins(np.array([-200.0, -0.1, 0.0, 0.3, 200.0])).tolist() == [0, 5, 6, 6, len(GAP_EDGES) - 2]


def test_gap_table_is_positive_where_right_items_are_more_common():
    table = gap_table(right=np.zeros(1000), wrong=np.full(1000, 10.0))
    assert len(table) == len(GAP_EDGES) - 1 and np.isfinite(table).all()   # 빈 구간도 무한대가 아니다
    assert table[gap_bins(np.array([0.0]))[0]] > 0 > table[gap_bins(np.array([10.0]))[0]]


CATALOG = [{"item_id": str(i), "title": f"{word} gadget", "store": store} for i, (word, store) in enumerate(
    [("cassette", "Old"), ("cassette", "Old"), ("cassette", "Old"), ("wireless", "New"), ("wireless", "New"),
     ("wireless", "New"), ("cassette", "Old"), ("wireless", "New"), ("cassette", ""), ("wireless", "")])]
# 낱말이 5개(MIN_ITEMS) 이상의 상품에 나와야 쓰인다: cassette 5개, wireless 5개
YEARS = np.array([2005.0, 2006.0, 2007.0, 2019.0, 2020.0, 2021.0])


def test_predict_release_learns_from_words_and_store():
    old, new, old_no_store, new_no_store = predict_release(CATALOG, np.arange(6), YEARS, np.array([6, 7, 8, 9]))
    assert old < 2010 < 2016 < new                       # 낱말과 store가 모두 맞음
    assert old_no_store < new_no_store                   # store가 비어 있으면 낱말로만


def test_predict_release_works_when_every_store_is_empty():
    catalog = [{**item, "store": ""} for item in CATALOG]
    old, new = predict_release(catalog, np.arange(6), YEARS, np.array([6, 7]))
    assert old < new


def test_release_by_fold_never_uses_the_items_own_years():
    rows = np.arange(6)
    moved = YEARS.copy()
    moved[0] += 500                                      # 상품 0의 시기만 바꿔도 상품 0의 예측은 그대로여야 한다
    before, after = (release_by_fold(CATALOG, rows, years, n_folds=3) for years in (YEARS, moved))
    assert after[0] == pytest.approx(before[0]) and not np.allclose(after[1:], before[1:])


def signal():
    """상품 0 = 본 상품(안 섞임), 1 = 본 상품(섞임), 2 = 안 본 상품(시기가 맞음), 3 = 안 본 상품(10년 차이)."""
    years = np.array([[2001, 2002, 2003, 2004, 2005], [2018, 2019, 2021, 2022, 2023]] + [[0] * 5] * 2)
    overlap = np.zeros(26)
    overlap[[0, 25]], overlap[8:18] = -4.0, 1.5
    gap = np.where(np.arange(len(GAP_EDGES) - 1) == len(GAP_EDGES) - 2, -2.0, 0.5)
    return TimeSignal(item_times=(years * YEAR_MS).astype(np.int64), seen=np.array([True, True, False, False]),
                      release=np.array([0.0, 0.0, 2020.0, 2010.0]), overlap=overlap, gap=gap)


QUERY_TIMES = (np.array([[2016, 2020, 2020.5, 2021.5, 2024]]) * YEAR_MS).astype(np.int64)


def test_time_signal_scores_seen_items_by_overlap_and_the_rest_by_predicted_release():
    rows = np.array([[3, 2, 1, 0]])
    assert middle_years(QUERY_TIMES) == pytest.approx([2020.5])
    assert signal().seen_scores(QUERY_TIMES, rows).tolist() == [[0.0, 0.0, 1.5, -4.0]]      # 안 본 상품은 0
    assert signal().scores(QUERY_TIMES, rows).tolist() == [[-2.0, 0.5, 1.5, -4.0]]


def test_time_signal_rejects_tables_of_the_wrong_size():
    with pytest.raises(ValueError):
        TimeSignal(np.zeros((1, 5)), np.array([True]), np.zeros(1), overlap=np.zeros(25), gap=np.zeros(len(GAP_EDGES) - 1))
