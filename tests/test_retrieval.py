import numpy as np
import pytest

from src.retrieval import top_k


def test_top_k_returns_highest_scores_in_descending_order():
    scores = np.array([[0.1, 0.9, 0.3, 0.7],
                       [5.0, 1.0, 4.0, 2.0]])
    indices, values = top_k(scores, k=2)
    assert indices.tolist() == [[1, 3], [0, 2]]
    assert np.allclose(values, [[0.9, 0.7], [5.0, 4.0]])


def test_top_k_can_return_every_column():
    indices, _ = top_k(np.array([[3.0, 1.0, 2.0]]), k=3)
    assert indices.tolist() == [[0, 2, 1]]


def test_top_k_rejects_k_larger_than_columns():
    with pytest.raises(ValueError):
        top_k(np.zeros((1, 3)), k=4)
