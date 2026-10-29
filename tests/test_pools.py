import numpy as np

from src.pools import masked_topk, pool_mask


def test_pool_mask_marks_excluded_false():
    assert pool_mask(5, [1, 3]).tolist() == [True, False, True, False, True]
    assert pool_mask(3, []).all()


def test_masked_topk_sorted_and_excludes_masked():
    scores = np.array([[0.1, 0.9, 0.5, 0.7], [1.0, 0.0, 0.2, 0.3]], np.float32)
    idx, sc = masked_topk(scores, np.array([True, False, True, True]), 2)
    assert idx.tolist() == [[3, 2], [0, 3]]
    assert np.allclose(sc, [[0.7, 0.5], [1.0, 0.3]])


def test_masked_topk_without_mask():
    idx, _ = masked_topk(np.array([[0.1, 0.9, 0.5]]), None, 3)
    assert idx.tolist() == [[1, 2, 0]]
