import pytest

from scripts.bm25plus_tune import pick_k1_b


def result(k1, b, hits):
    return {"k1": k1, "b": b, "recall@10": hits / 2000}   # R@10은 1/2000 단위


def test_pick_switches_when_gain_is_exactly_min_gain():
    # 813/2000 − 803/2000은 부동소수로 0.004999…지만 0.005로 보고 바꾼다
    results = [result(3.0, 1.0, 803), result(2.0, 0.75, 813)]
    assert pick_k1_b(results) == (2.0, 0.75)


def test_pick_keeps_current_for_small_gain():
    results = [result(3.0, 1.0, 803), result(2.0, 0.75, 812)]
    assert pick_k1_b(results) == (3.0, 1.0)


def test_pick_keeps_current_when_best_only_ties():
    results = [result(2.0, 0.75, 803), result(3.0, 1.0, 803)]
    assert pick_k1_b(results) == (3.0, 1.0)


def test_pick_rejects_results_without_current():
    with pytest.raises(ValueError):
        pick_k1_b([result(2.0, 0.75, 803)])
