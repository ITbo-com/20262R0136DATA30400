import numpy as np
import pytest

from src.demand import FLOOR, apply_demand, item_demand

# 손 계산 예시: 상품 A(0), B(1), C(2). 세 질의 모두 A가 1등이지만 정답은 A, B, C
#   min-max → 질의1 [1, 0.4, 0], 질의2 [1, 0.92, 0], 질의3 [A 1, C 0.9, B 0]
ROWS = np.array([[0, 1, 2], [0, 1, 2], [0, 2, 1]])
SCORES = np.array([[20.0, 14.0, 10.0], [40.0, 37.6, 10.0], [30.0, 28.0, 10.0]])
GOLD = [0, 1, 2]


def test_item_demand_adds_up_one_vote_per_query():
    demand = item_demand([(ROWS, SCORES)], n_items=4)
    assert demand == pytest.approx([2.271, 0.388, 0.341, 0.0], abs=0.001)   # 상품 3은 후보에 없음 → 0
    assert demand.sum() == pytest.approx(3.0)                              # 질의 3개 = 표 3장


def test_item_demand_is_the_same_when_queries_are_split_over_runs():
    # dev에서는 dev 순위표 + trainpart 순위표, 두 파일의 표를 더한다
    together = item_demand([(ROWS, SCORES)], n_items=3)
    split = item_demand([(ROWS[:1], SCORES[:1]), (ROWS[1:], SCORES[1:])], n_items=3)
    assert split == pytest.approx(together)


def test_item_demand_ignores_queries_whose_scores_are_all_equal():
    # 맞는 단어가 하나도 없으면 모든 점수가 0이고 순서는 행 번호 순일 뿐 → 투표하지 않는다
    blank = (np.array([[0, 1, 2]]), np.zeros((1, 3)))
    assert item_demand([(ROWS, SCORES), blank], n_items=3) == pytest.approx(item_demand([(ROWS, SCORES)], n_items=3))


def test_item_demand_only_counts_the_top_depth_items():
    demand = item_demand([(ROWS, SCORES)], n_items=3, depth=2)
    assert demand[2] == pytest.approx(np.exp(-1 / 0.15) / (1 + np.exp(-1 / 0.15)))   # 질의3의 2등으로만 표를 받음
    assert demand.sum() == pytest.approx(3.0)


def test_item_demand_adds_the_extra_evidence_before_sharing_the_vote():
    extra = np.array([[0.0, 0.0, 0.0], [-9.0, 0.0, 0.0], [0.0, 0.0, 0.0]])    # 질의2: A는 시기가 맞지 않음 → 표가 B로
    plain, with_extra = (item_demand([(ROWS, SCORES)], n_items=3, extra=e) for e in (None, [extra]))
    assert with_extra[0] < plain[0] - 0.6 and with_extra[1] > plain[1] + 0.6
    assert with_extra.sum() == pytest.approx(3.0)
    assert (item_demand([(ROWS, SCORES)], n_items=3, extra=[np.zeros((3, 3))]) == plain).all()


@pytest.mark.parametrize("extra", ([np.zeros((3, 2))], [np.zeros((3, 3))] * 2, [np.full((3, 3), np.nan)]))
def test_item_demand_rejects_extra_that_does_not_fit_the_runs(extra):
    with pytest.raises(ValueError):
        item_demand([(ROWS, SCORES)], n_items=3, extra=extra)


def test_apply_demand_moves_each_gold_to_the_top():
    demand = item_demand([(ROWS, SCORES)], n_items=3)
    rows, scores = apply_demand(ROWS, SCORES, demand, strength=0.07)
    assert rows[:, 0].tolist() == GOLD
    assert scores[:, 0] == pytest.approx([0.943, 0.986, 0.975], abs=0.001)
    assert (np.diff(scores, axis=1) <= 0).all()                              # 새 점수로 내림차순


def test_apply_demand_with_zero_strength_keeps_the_order():
    tied = np.array([[3.0, 2.0, 2.0]])                                       # 동점 → 원래 순위가 높은 쪽이 앞
    rows, _ = apply_demand(np.array([[7, 9, 4]]), tied, np.full(10, 0.5), strength=0.0)
    assert rows.tolist() == [[7, 9, 4]]


def test_apply_demand_floors_items_nobody_asked_for():
    _, scores = apply_demand(np.array([[0, 1]]), np.array([[1.0, 0.0]]), np.array([1.0, 0.0]), strength=0.1)
    assert scores[0].tolist() == pytest.approx([1.0, -0.1 * np.log(FLOOR)])   # log(0) = −∞가 아니라 바닥값


def test_apply_demand_keeps_every_candidate_it_is_given():
    # 깊이는 순위표를 만드는 쪽(재순위화 K)이 정한다. 여기서 100개로 다시 자르면 K 200의 101~200등이 사라진다
    rows, scores = np.arange(200)[None, :], np.linspace(1.0, 0.0, 200)[None, :]
    demand = np.ones(200)
    demand[150] = 1e-3                                                       # 151등만 아무도 안 찾는 상품
    ranked, _ = apply_demand(rows, scores, demand, strength=0.2)
    assert ranked.shape == (1, 200) and ranked[0, 0] == 150


@pytest.mark.parametrize("rows, scores, strength", [
    (ROWS, SCORES[:, :2], 0.1),                                  # 모양이 다름
    (ROWS, SCORES, -0.1),                                        # 음수 세기
    (ROWS, SCORES[:, ::-1], 0.1),                                # 1등부터가 아님 → 상위 depth개를 잘못 자른다
    (ROWS, np.where(SCORES == 14.0, np.nan, SCORES), 0.1),       # 깨진 점수
])
def test_apply_demand_rejects_bad_input(rows, scores, strength):
    with pytest.raises(ValueError):
        apply_demand(rows, scores, np.ones(3), strength)


def test_item_demand_rejects_unsorted_scores():
    with pytest.raises(ValueError):
        item_demand([(ROWS, SCORES[:, ::-1])], n_items=3)


def test_apply_demand_without_bonus_equals_zero_bonus():
    demand = item_demand([(ROWS, SCORES)], n_items=3)
    plain = apply_demand(ROWS, SCORES, demand, strength=0.07)
    zero = apply_demand(ROWS, SCORES, demand, strength=0.07, bonus=np.zeros((3, 3)))
    assert (plain[0] == zero[0]).all() and (plain[1] == zero[1]).all()


@pytest.mark.parametrize("bonus", [np.zeros((3, 2)), np.full((3, 3), np.nan)])   # 모양이 다름, 깨진 점수
def test_apply_demand_rejects_a_bad_bonus(bonus):
    with pytest.raises(ValueError):
        apply_demand(ROWS, SCORES, np.ones(3), strength=0.07, bonus=bonus)
