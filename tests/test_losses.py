import math

import pytest
import torch

from src.losses import group_listwise_loss, init_bias, listwise_loss, pointwise_loss

S = torch.tensor([[2.0, 0.0],
                  [1.0, 1.0]])   # 행 = 질의, 열 = 상품, 대각선 = 정답


def test_listwise_matches_hand_calculation():
    expected = (math.log(1 + math.exp(-2)) + math.log(2)) / 2
    assert listwise_loss(S).item() == pytest.approx(expected, rel=1e-5)


def test_listwise_ignores_constant_shift():
    # softmax는 모든 칸에 같은 값을 더해도 그대로 → 점수가 180 근처여도 차이만 중요
    assert listwise_loss(S + 180).item() == pytest.approx(listwise_loss(S).item(), rel=1e-5)


def test_pointwise_matches_hand_calculation():
    # logit = S − b = [[1, −1], [0, 0]], 정답 칸 가중치 = 2 − 1 = 1
    expected = (2 * math.log(1 + math.exp(-1)) + 2 * math.log(2)) / 4
    assert pointwise_loss(S, torch.tensor(1.0)).item() == pytest.approx(expected, rel=1e-5)


def test_pointwise_weights_positive_cells_by_batch_minus_one():
    # 3×3, logit 전부 0 → 칸마다 log 2, 정답 3칸은 가중치 2
    loss = pointwise_loss(torch.zeros(3, 3), torch.tensor(0.0))
    assert loss.item() == pytest.approx(4 / 3 * math.log(2), rel=1e-5)


def test_pointwise_depends_on_absolute_scores():
    # BCE는 절대 크기를 본다 → 기준점 b가 필요한 이유
    b = torch.tensor(1.0)
    assert pointwise_loss(S + 180, b).item() != pytest.approx(pointwise_loss(S, b).item(), rel=1e-3)


def test_init_bias_is_midpoint_of_positive_and_negative_means():
    assert init_bias(S) == pytest.approx(1.0)


# ---------- 재순위화: 정답 = 0번 칸 ----------

def test_group_listwise_matches_hand_calculation():
    scores = torch.tensor([[2.0, 0.0, 0.0],
                           [0.0, 1.0, 1.0]])   # 행 = 질의, 0번 칸 = 정답, 나머지 = 오답
    expected = (math.log(1 + 2 * math.exp(-2)) + math.log(1 + 2 * math.e)) / 2
    assert group_listwise_loss(scores).item() == pytest.approx(expected, rel=1e-5)


def test_group_listwise_shrinks_as_the_answer_score_grows():
    low = group_listwise_loss(torch.tensor([[0.0, 1.0, 1.0]]))
    high = group_listwise_loss(torch.tensor([[3.0, 1.0, 1.0]]))
    assert high.item() < low.item()
