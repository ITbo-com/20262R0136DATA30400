import numpy as np

from src.postprocess import dual_softmax


def test_lam_zero_keeps_order():
    out = dual_softmax(np.array([[0, 1, 2]]), np.array([[3.0, 2.0, 1.0]]), tau=1.0, lam=0.0)
    assert np.argsort(-out, 1).tolist() == [[0, 1, 2]]


def test_competition_demotes_item_claimed_by_more_confident_query():
    # 상품 0을 질의 A(2.0)와 질의 B(5.0)가 함께 후보로 가짐 → A에서는 상품 1이 위로 올라와야 함
    out = dual_softmax(np.array([[0, 1], [0, 2]]), np.array([[2.0, 1.8], [5.0, 0.0]]), tau=1.0, lam=1.0)
    assert out[0, 1] > out[0, 0]
