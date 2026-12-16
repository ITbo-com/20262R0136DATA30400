import numpy as np
import pytest

from src.one_to_one import N_FEATURES, match_probability, one_owner, settle

SOFTMAX = np.array([10.0, 0, 0, 0, 0])   # 점수 차이만 보는 계수 = 온도 0.1의 softmax


def test_match_probability_is_a_softmax_when_only_the_score_counts():
    scores = np.array([[1.0, 0.9, 0.7]])
    want = np.exp(scores / 0.1) / np.exp(scores / 0.1).sum()
    assert match_probability(scores, SOFTMAX, missing=0.2) == pytest.approx(0.8 * want)   # 0.2 = 정답이 후보에 없을 확률


def test_match_probability_uses_the_rank_and_the_lead_of_the_first():
    scores = np.array([[1.0, 0.6, 0.6]])
    rank_only = match_probability(scores, np.array([0, -1.0, 0, 0, 0]), missing=0.0)[0]
    assert rank_only == pytest.approx(np.array([1, 1 / 2, 1 / 3]) / (1 + 1 / 2 + 1 / 3))   # exp(−log(1 + 앞선 후보 수))
    lead_only = match_probability(scores, np.array([0, 0, 0, 1.0, 0]), missing=0.0)[0]
    assert lead_only[0] / lead_only[1] == pytest.approx(np.exp(0.4)) and lead_only[1] == lead_only[2]


@pytest.mark.parametrize("scores, weights", (
    (np.array([[0.5, 1.0]]), SOFTMAX),                    # 내림차순이 아님
    (np.array([[1.0, np.nan]]), SOFTMAX),
    (np.array([[1.0, 0.5]]), np.zeros(N_FEATURES - 1)),   # 계수 개수가 다름
))
def test_match_probability_rejects_bad_input(scores, weights):
    with pytest.raises(ValueError):
        match_probability(scores, weights, missing=0.1)


# 상품 A(0), B(1), C(2). 질의1은 A가 확실하고, 질의2는 A와 B 사이에서 망설인다
ROWS = np.array([[0, 2], [0, 1]])
PROB = np.array([[0.88, 0.02], [0.47, 0.43]])


def test_one_owner_lowers_an_item_that_another_query_surely_owns():
    share = one_owner(ROWS, PROB, n_items=3, missing=0.1)
    assert share[1, 0] < 0.5 * share[0, 0]                # A는 질의1의 것이므로 질의2에서 크게 깎인다
    assert share[0, 1] == pytest.approx(1.0) and share[1, 1] == pytest.approx(1.0)   # 다투는 질의가 없는 상품은 그대로


def test_one_owner_leaves_the_items_at_most_one_query_each():
    rng = np.random.default_rng(0)
    rows = np.array([rng.permutation(30)[:10] for _ in range(25)])
    prob = rng.dirichlet(np.full(10, 0.3), size=25) * 0.9
    left = prob / 0.1 * one_owner(rows, prob, n_items=30, missing=0.1)
    left /= 1 + left.sum(axis=1, keepdims=True)
    before, after = (np.bincount(rows.ravel(), weights=p.ravel(), minlength=30) for p in (prob, left))
    assert before.max() > 1.3 and after.max() < 1.02


def test_settle_gives_the_contested_item_to_the_surer_query():
    scores = np.array([[1.0, 0.5], [1.0, 0.98]])
    rows, new = settle(ROWS, scores, SOFTMAX, missing=0.1, n_items=3)
    assert rows.tolist() == [[0, 2], [1, 0]]
    assert (np.diff(new, axis=1) <= 0).all()


def test_settle_keeps_the_order_when_no_item_is_shared():
    rows = np.array([[0, 1], [2, 3]])
    assert (settle(rows, np.array([[1.0, 0.9], [0.8, 0.1]]), SOFTMAX, missing=0.1, n_items=4)[0] == rows).all()
