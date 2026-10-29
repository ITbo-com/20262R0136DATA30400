"""모델 테스트용 아주 작은 무작위 BERT (네트워크 없이 tmp 폴더에 만들어 저장)."""
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "apple", "green", "car", "engine", "oil",
         "mug", "cup", "|", "."]


def _save_tiny(model_cls, path, **extra):
    (path / "vocab.txt").write_text("\n".join(VOCAB), encoding="utf-8")
    BertTokenizerFast(vocab_file=str(path / "vocab.txt")).save_pretrained(path)
    config = BertConfig(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=64, **extra)
    torch.manual_seed(0)
    model_cls(config).save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def tiny_bert(tmp_path_factory):
    return _save_tiny(BertModel, tmp_path_factory.mktemp("tiny_bert"))


@pytest.fixture(scope="session")
def tiny_cross(tmp_path_factory):
    return _save_tiny(BertForSequenceClassification, tmp_path_factory.mktemp("tiny_cross"), num_labels=1)
