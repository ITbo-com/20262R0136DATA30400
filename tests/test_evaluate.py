import pytest

from src.evaluate import recall_at_k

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
