import numpy as np
import pytest
import torch

from src.losses import group_listwise_loss
from src.rerank import score, single_inputs
from src.train_rerank import RerankConfig, check_groups, epoch_negatives, sample_negatives, train
from src.utils import SEED
from tests.test_rerank import SPECIAL, tiny_cross_encoder

# 장난감 데이터: 질의 i의 리뷰는 토큰 10+i, 정답 상품 i도 토큰 10+i → 짝을 맞히는 법을 쉽게 배울 수 있다
N_QUERIES = 8
TOY_REVIEWS = [[[10 + i, 10 + i], [10 + i]] for i in range(N_QUERIES)]       # 질의마다 리뷰 2개
TOY_ITEMS = [[10 + j] for j in range(12)]                                     # catalog 상품 12개
TOY_GOLD = np.arange(N_QUERIES)                                               # 질의 i의 정답 = 상품 i
TOY_CANDS = np.stack([np.roll(np.arange(12), -i) for i in range(N_QUERIES)])  # 질의 i의 후보: 상품 i부터 12개


def toy_config(**overrides) -> RerankConfig:
    base = dict(epochs=10, queries_per_step=4, group_size=4, neg_depth=12, lr=3e-3, warmup_ratio=0.0,
                max_len=32, review_share=8)
    return RerankConfig(**{**base, **overrides})


def test_sample_negatives_excludes_gold_and_stays_within_depth():
    rng = np.random.default_rng(0)
    cand = np.arange(100, 400)                          # 후보 300개, 1등 = 행 100
    for _ in range(50):
        negs = sample_negatives(cand, gold=150, n=15, depth=200, rng=rng)
        assert len(set(negs.tolist())) == 15            # 중복 없이 15개
        assert 150 not in negs                          # 정답은 뽑지 않는다
        assert negs.min() >= 100 and negs.max() < 300   # 상위 200 안 (행 100~299)


def test_sample_negatives_needs_enough_candidates():
    with pytest.raises(ValueError):
        sample_negatives(np.array([1, 2, 3]), gold=2, n=3, depth=3, rng=np.random.default_rng(0))


def test_epoch_negatives_are_reproducible_and_change_every_epoch():
    cfg = RerankConfig()                                       # 그룹 16 → 오답 15, 상위 200
    cands = np.stack([np.arange(300) + i for i in range(5)])
    gold = np.array([3, 50, 199, 250, 7])                      # 질의 3의 정답(250)은 상위 200 밖 → 그대로 오답만 뽑힌다
    first = epoch_negatives(cands, gold, cfg, epoch=1)
    assert first.shape == (5, 15)
    assert np.array_equal(first, epoch_negatives(cands, gold, cfg, epoch=1))      # 같은 epoch → 같은 오답 (시드 42 + epoch)
    assert not np.array_equal(first, epoch_negatives(cands, gold, cfg, epoch=2))  # epoch마다 새로
    assert not (first == gold[:, None]).any()
    assert all(np.isin(first[i], cands[i, :200]).all() for i in range(5))   # 정답이 상위 200 밖이어도 오답은 상위 200 안에서만


def test_check_groups_stops_when_the_answer_is_also_a_negative():
    check_groups(np.array([[1, 2, 3], [4, 5, 6]]))
    with pytest.raises(RuntimeError):
        check_groups(np.array([[1, 2, 3], [4, 4, 6]]))


@pytest.mark.parametrize("layout", ["joint", "single"])
def test_train_reduces_loss_on_toy_data(layout):
    result = train(tiny_cross_encoder(), TOY_REVIEWS, TOY_GOLD, TOY_CANDS, TOY_ITEMS, SPECIAL, toy_config(layout=layout))
    losses = result["epoch_losses"]
    assert len(losses) == 10
    assert losses[-1] < 0.8 * losses[0]          # 우연한 흔들림이 아니라 확실히 내려간다


def test_train_calls_epoch_callback_with_epoch_and_loss():
    seen = []
    train(tiny_cross_encoder(), TOY_REVIEWS, TOY_GOLD, TOY_CANDS, TOY_ITEMS, SPECIAL, toy_config(epochs=2),
          on_epoch_end=lambda epoch, loss: seen.append((epoch, isinstance(loss, float))))
    assert seen == [(1, True), (2, True)]


def test_train_rejects_unknown_layout():
    with pytest.raises(ValueError):
        train(tiny_cross_encoder(), TOY_REVIEWS, TOY_GOLD, TOY_CANDS, TOY_ITEMS, SPECIAL, toy_config(layout="max"))


def test_train_stops_on_non_finite_loss(monkeypatch):
    # 손실이 NaN이면 (학습 발산) 그 자리에서 멈춘다
    monkeypatch.setattr("src.train_rerank.group_listwise_loss", lambda scores: scores.sum() * float("nan"))
    with pytest.raises(RuntimeError):
        train(tiny_cross_encoder(), TOY_REVIEWS, TOY_GOLD, TOY_CANDS, TOY_ITEMS, SPECIAL, toy_config(epochs=1))


def test_train_scores_each_group_in_order(monkeypatch):
    # 점수표의 각 행 = 그 질의의 그룹 (0번 칸 = 정답), 순서 그대로
    reviews = [[[10 + i], [20 + i]] for i in range(N_QUERIES)]
    captured = []

    def spy(scores):
        captured.append(scores.detach().clone())
        return group_listwise_loss(scores)

    monkeypatch.setattr("src.train_rerank.group_listwise_loss", spy)
    model = tiny_cross_encoder()
    cfg = toy_config(epochs=1, layout="single", lr=0.0)
    train(model, reviews, TOY_GOLD, TOY_CANDS, TOY_ITEMS, SPECIAL, cfg)

    negs = epoch_negatives(TOY_CANDS, TOY_GOLD, cfg, 1)
    order = torch.randperm(N_QUERIES, generator=torch.Generator().manual_seed(SEED)).tolist()
    idx = order[:cfg.queries_per_step]
    expected = np.array([[score(model, single_inputs(reviews[q], TOY_ITEMS[row], SPECIAL, cfg.max_len, cfg.review_share)).mean()
                          for row in np.concatenate([[TOY_GOLD[q]], negs[q]])] for q in idx])
    assert np.allclose(captured[0].numpy(), expected, atol=1e-5)


def test_train_rejects_uneven_reviews_and_too_few_queries():
    uneven = [list(r) for r in TOY_REVIEWS]
    uneven[0] = [[10], [10], [10]]                  # 질의 0만 리뷰 3개 (나머지 2개)
    with pytest.raises(ValueError):
        train(tiny_cross_encoder(), uneven, TOY_GOLD, TOY_CANDS, TOY_ITEMS, SPECIAL, toy_config(layout="single"))
    with pytest.raises(ValueError):
        train(tiny_cross_encoder(), TOY_REVIEWS[:2], TOY_GOLD[:2], TOY_CANDS[:2], TOY_ITEMS, SPECIAL, toy_config())
