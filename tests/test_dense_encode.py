import numpy as np
import pytest

from scripts.dense_encode import encode_pair, parse_run
from src.dense import encode, item_ids, query_ids
from tests.test_dense import StubTokenizer, tiny_bert


class SmallStub(StubTokenizer):
    """tiny_bert의 단어장(40개) 안에 들도록 단어 토큰 id를 100 + 길이 → 4 + 길이로 바꾼다."""

    def __call__(self, texts, **kwargs):
        out = super().__call__(texts, **kwargs)
        return {"input_ids": [[i - 96 if i >= 100 else i for i in ids] for ids in out["input_ids"]]}


def test_parse_run_reads_settings_from_name():
    assert parse_run("dense_listwise_384") == ("listwise", 384, False)
    assert parse_run("dense_pointwise_256_aug") == ("pointwise", 256, True)


def test_parse_run_rejects_other_names():
    with pytest.raises(ValueError):
        parse_run("bm25plus")


def test_encode_pair_encodes_items_and_queries_with_one_model():
    tok, model = SmallStub(), tiny_bert()
    catalog = [{"item_id": "I0", "title": "red mug"}, {"item_id": "I1", "title": "a b c d e f g h"}]
    queries = [{"query_id": "q1", "reviews": [{"text": "nice mug"}, {"text": "red"}]}]
    item_embs, query_embs = encode_pair(tok, model, catalog, queries, item_len=4, device="cpu")
    assert item_embs.shape == (2, 32) and query_embs.shape == (1, 32)
    assert np.allclose(item_embs, encode(model, item_ids(tok, catalog, 4)))   # 상품은 item_len에서 자른다
    assert np.allclose(query_embs, encode(model, query_ids(tok, queries)))
