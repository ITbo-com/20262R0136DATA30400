import numpy as np
import pytest

from src.train_rerank import RerankConfig, check_groups, epoch_negatives, sample_negatives, train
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
