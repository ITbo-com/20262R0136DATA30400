import numpy as np
import pytest

from scripts.dense_encode import encode_what, files_to_make, parse_run
from scripts.hybrid_files import embedding_path
from src.dense import encode, item_ids, query_ids
from src.retrieval import save_embeddings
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


def test_files_to_make_adds_trainpart_queries_and_can_skip_existing(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    assert files_to_make("toy", "trainpart", skip_existing=False) == ["items", "dev", "trainpart"]
    assert files_to_make("toy", "full", skip_existing=False) == ["items", "test"]
    save_embeddings(embedding_path("toy", "trainpart", "items"), np.zeros((1, 2)), ["I0"])
    assert files_to_make("toy", "trainpart", skip_existing=True) == ["dev", "trainpart"]       # 있는 파일은 건너뜀
    assert files_to_make("toy", "trainpart", skip_existing=False) == ["items", "dev", "trainpart"]   # 기본: 모두 다시
    for what in ("dev", "trainpart"):
        save_embeddings(embedding_path("toy", "trainpart", what), np.zeros((1, 2)), ["q"])
    assert files_to_make("toy", "trainpart", skip_existing=True) == []   # 모두 있으면 만들 것이 없다 → main()이 모델 없이 건너뜀


def test_encode_what_encodes_items_or_one_split_of_queries():
    tok, model = SmallStub(), tiny_bert()
    catalog = [{"item_id": "I0", "title": "red mug"}, {"item_id": "I1", "title": "a b c d e f g h"}]
    queries_of = {"trainpart": [{"query_id": "q1", "reviews": [{"text": "nice mug"}, {"text": "red"}]}]}
    embs, ids = encode_what(tok, model, "items", catalog, queries_of, item_len=4, device="cpu")
    assert ids == ["I0", "I1"] and np.allclose(embs, encode(model, item_ids(tok, catalog, 4)))   # 상품은 item_len에서 자른다
    embs, ids = encode_what(tok, model, "trainpart", catalog, queries_of, item_len=4, device="cpu")
    assert ids == ["q1"] and np.allclose(embs, encode(model, query_ids(tok, queries_of["trainpart"])))
