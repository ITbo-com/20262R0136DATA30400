import numpy as np
import pytest

from src.evaluate import gold_rows, recall_at_k, recall_at_k_rows

GOLD = {"q1": "I1", "q2": "I2"}


def test_all_correct_is_one():
    assert recall_at_k({"q1": ["I1"], "q2": ["I9", "I2"]}, GOLD) == 1.0


def test_all_wrong_is_zero():
    assert recall_at_k({"q1": ["I9"], "q2": ["I8"]}, GOLD) == 0.0


def test_partial():
    assert recall_at_k({"q1": ["I1"], "q2": ["I8"]}, GOLD) == 0.5


def test_hit_beyond_k_not_counted():
    assert recall_at_k({"q1": ["I9", "I1"], "q2": ["I2"]}, GOLD, k=1) == 0.5


def test_missing_prediction_raises():
    with pytest.raises(KeyError):
        recall_at_k({"q1": ["I1"]}, GOLD)


def test_extra_predictions_ignored():
    assert recall_at_k({"q1": ["I1"], "q2": ["I2"], "q3": ["I3"]}, GOLD) == 1.0


# ---------- 행 번호 기반 ----------
ITEMS = ["I0", "I1", "I2", "I3"]


def test_gold_rows_maps_gold_items_to_catalog_rows():
    queries = [{"query_id": "q1", "item_id": "I2"}, {"query_id": "q2", "item_id": "I0"}]
    assert gold_rows(queries, ITEMS).tolist() == [2, 0]


def test_recall_at_k_rows_matches_recall_at_k():
    rows = np.array([[1, 2, 3], [0, 3, 2], [3, 0, 1]])
    gold = np.array([2, 1, 3])
    preds = {f"q{i}": [ITEMS[r] for r in row] for i, row in enumerate(rows)}
    gold_ids = {f"q{i}": ITEMS[g] for i, g in enumerate(gold)}
    for k in (1, 2, 3):
        assert recall_at_k_rows(rows, gold, k) == recall_at_k(preds, gold_ids, k)


def test_recall_at_k_rows_rejects_k_beyond_depth():
    with pytest.raises(ValueError):
        recall_at_k_rows(np.zeros((1, 3), dtype=int), np.zeros(1, dtype=int), k=4)


def test_recall_at_k_rows_rejects_mismatched_query_counts():
    # 길이 1짜리가 섞이면 numpy가 조용히 늘려 계산해 버리므로 막는다
    with pytest.raises(ValueError):
        recall_at_k_rows(np.array([[3, 1], [0, 2], [1, 3]]), np.array([3]), k=1)
