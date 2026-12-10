import pytest
import torch
from transformers import BertConfig, BertModel

from src.train_dense import TrainConfig, epoch_queries, linear_warmup, train

SPECIAL = (1, 2, 3)                                   # [CLS], [SEP], 구분자
REVIEWS = [[[10, 11], [12], [13, 14], [15], [16]]]    # 질의 1개, 리뷰 5개

# 장난감 데이터: 질의 i의 리뷰는 토큰 10+i로만, 정답 상품 i도 토큰 10+i → 짝을 맞히는 법을 쉽게 배울 수 있다
TOY_REVIEWS = [[[10 + i, 10 + i], [10 + i]] for i in range(8)]
TOY_ITEMS = [[1, 10 + i, 2] for i in range(8)]


def tiny_bert() -> BertModel:
    torch.manual_seed(42)
    config = BertConfig(vocab_size=40, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=64)
    return BertModel(config, add_pooling_layer=False)


def toy_config(**overrides) -> TrainConfig:
    base = dict(epochs=10, batch_size=4, lr=1e-3, bias_lr=1e-1, warmup_ratio=0.0, query_max_len=16)
    return TrainConfig(**{**base, **overrides})


def test_linear_warmup_rises_then_decays():
    assert [linear_warmup(s, warmup=10, total=100) for s in (0, 5, 10, 55, 100)] == [0.0, 0.5, 1.0, 0.5, 0.0]


def test_epoch_queries_without_augment_uses_all_reviews():
    cfg = TrainConfig(query_max_len=32)
    assert epoch_queries(REVIEWS, SPECIAL, cfg, epoch=1) == [[1, 10, 11, 3, 12, 3, 13, 14, 3, 15, 3, 16, 2]]


def test_epoch_queries_augment_picks_3_to_5_reviews_reproducibly():
    cfg = TrainConfig(query_max_len=32, augment=True)
    many = REVIEWS * 50
    first = epoch_queries(many, SPECIAL, cfg, epoch=1)
    assert first == epoch_queries(many, SPECIAL, cfg, epoch=1)     # 같은 epoch → 같은 결과 (시드 42 + epoch)
    assert first != epoch_queries(many, SPECIAL, cfg, epoch=2)     # epoch이 바뀌면 다른 부분집합
    assert {q.count(3) + 1 for q in first} == {3, 4, 5}            # 구분자 수 + 1 = 고른 리뷰 수


@pytest.mark.parametrize("loss", ["listwise", "pointwise"])
def test_train_reduces_loss_on_toy_data(loss):
    result = train(tiny_bert(), TOY_REVIEWS, TOY_ITEMS, SPECIAL, toy_config(loss=loss))
    assert len(result["epoch_losses"]) == 10
    assert result["epoch_losses"][-1] < result["epoch_losses"][0]


def test_train_returns_bias_only_for_pointwise():
    assert train(tiny_bert(), TOY_REVIEWS, TOY_ITEMS, SPECIAL, toy_config(loss="listwise", epochs=1))["bias"] is None
    bias = train(tiny_bert(), TOY_REVIEWS, TOY_ITEMS, SPECIAL, toy_config(loss="pointwise", epochs=1))["bias"]
    assert isinstance(bias, float)


def test_train_calls_epoch_callback_with_epoch_and_loss():
    seen = []
    train(tiny_bert(), TOY_REVIEWS, TOY_ITEMS, SPECIAL, toy_config(epochs=2),
          on_epoch_end=lambda epoch, loss: seen.append((epoch, isinstance(loss, float))))
    assert seen == [(1, True), (2, True)]


def test_pointwise_bias_starts_from_init_bias(monkeypatch):
    # b 학습률 0 → b는 첫 배치에서 init_bias가 정한 값 그대로 남아야 한다
    monkeypatch.setattr("src.train_dense.init_bias", lambda scores: 7.0)
    result = train(tiny_bert(), TOY_REVIEWS, TOY_ITEMS, SPECIAL, toy_config(loss="pointwise", epochs=1, bias_lr=0.0))
    assert result["bias"] == pytest.approx(7.0)
