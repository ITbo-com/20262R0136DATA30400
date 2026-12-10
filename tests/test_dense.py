import numpy as np
import torch
from transformers import BertConfig, BertModel

from src.dense import (embed, encode, item_ids, mean_pool, pack_query, pad_batch, query_ids,
                       ranked_item_ids, search, special_ids, tokenize_reviews)

CLS, SEP, BAR = 1, 2, 3


def tiny_bert() -> BertModel:
    """다운로드 없이 만드는 아주 작은 BERT (층 2개, 32차원, 무작위 초기화)."""
    torch.manual_seed(42)
    config = BertConfig(vocab_size=40, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=64)
    return BertModel(config, add_pooling_layer=False)


class StubTokenizer:
    """테스트용 가짜 토크나이저: 단어 하나 = 토큰 하나, 토큰 id = 100 + 단어 길이."""
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def convert_tokens_to_ids(self, token):
        return 3 if token == "|" else 100

    def __call__(self, texts, add_special_tokens=True, truncation=False, max_length=None):
        out = []
        for text in texts:
            ids = [100 + len(w) for w in text.split()]
            if add_special_tokens:
                if truncation and max_length:
                    ids = ids[:max_length - 2]
                ids = [1, *ids, 2]
            out.append(ids)
        return {"input_ids": out}


# ---------- 질의 토큰 만들기 ----------

def test_pack_query_keeps_everything_when_it_fits():
    assert pack_query([[5, 6], [7]], max_len=10, cls_id=CLS, sep_id=SEP, bar_id=BAR) == [1, 5, 6, 3, 7, 2]


def test_pack_query_shares_budget_without_dropping_reviews():
    # 예산 = 12 − 2(CLS, SEP) − 2(구분자) = 8 → 리뷰별 [3, 2, 3]
    ids = pack_query([[5] * 10, [6] * 2, [7] * 10], max_len=12, cls_id=CLS, sep_id=SEP, bar_id=BAR)
    assert ids == [1, 5, 5, 5, 3, 6, 6, 3, 7, 7, 7, 2]


# ---------- 배치·pooling ----------

def test_pad_batch_right_pads_and_masks():
    ids, mask = pad_batch([[1, 2, 3], [4]], pad_id=0)
    assert ids.tolist() == [[1, 2, 3], [4, 0, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_mean_pool_ignores_padding():
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])   # 세 번째 칸은 패딩
    mask = torch.tensor([[1, 1, 0]])
    assert mean_pool(hidden, mask).tolist() == [[2.0, 3.0]]


# ---------- 토크나이저로 질의·상품 토큰 만들기 ----------

QUERIES = [{"reviews": [{"text": "aa b"}, {"text": "ccc"}]},
           {"reviews": [{"text": "dddd"}]}]


def test_tokenize_reviews_keeps_query_and_review_structure():
    assert tokenize_reviews(StubTokenizer(), QUERIES) == [[[102, 101], [103]], [[104]]]


def test_special_ids_are_cls_sep_bar():
    assert special_ids(StubTokenizer()) == (1, 2, 3)


def test_query_ids_packs_each_query():
    assert query_ids(StubTokenizer(), QUERIES, max_len=16) == [[1, 102, 101, 3, 103, 2], [1, 104, 2]]


def test_item_ids_uses_item_text_and_truncates():
    item = {"item_id": "I1", "title": "aa", "store": "b"}      # item_text → "aa | b"
    assert item_ids(StubTokenizer(), [item], max_len=4) == [[1, 102, 101, 2]]


# ---------- 인코딩·검색 ----------

def test_encode_matches_one_by_one_and_keeps_order():
    model = tiny_bert().eval()
    lists = [[1, 5, 6, 7, 2], [1, 8, 2], [1, 9, 10, 2], [1, 11, 12, 13, 14, 15, 2]]
    batched = encode(model, lists, batch_size=2)               # 길이순 정렬 → 묶음 → 원래 순서로 복원
    with torch.no_grad():
        single = np.vstack([embed(model, *pad_batch([x])).numpy() for x in lists])
    assert batched.shape == (4, 32)
    assert np.allclose(batched, single, atol=1e-5)


def test_search_returns_top_k_by_dot_product():
    queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    items = np.array([[0.9, 0.0], [0.0, 2.0], [0.5, 0.5]], dtype=np.float32)
    indices, scores = search(queries, items, k=2)
    assert indices.tolist() == [[0, 2], [1, 2]]
    assert np.allclose(scores, [[0.9, 0.5], [2.0, 0.5]])


def test_ranked_item_ids_maps_rows_to_ids():
    queries = np.array([[1.0, 0.0]], dtype=np.float32)
    items = np.array([[0.9, 0.0], [0.0, 2.0], [0.5, 0.5]], dtype=np.float32)
    assert ranked_item_ids(queries, items, ["A", "B", "C"], k=2) == [["A", "C"]]
