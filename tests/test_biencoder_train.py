import random

import numpy as np
import torch

from src.biencoder_train import info_nce_loss, make_epoch_examples, train_biencoder
from src.dense import Encoder


def test_info_nce_lower_when_positives_align():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    good = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    bad = torch.tensor([[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]])
    assert info_nce_loss(q, good, 0.1) < info_nce_loss(q, bad, 0.1)


def test_info_nce_masks_duplicate_of_gold():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    d = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    # 2번 칸은 질의 0의 정답(상품 7)과 같은 상품 → 오답 취급하면 안 되므로 가려진다
    assert info_nce_loss(q, d, 0.1, torch.tensor([7, 8, 7, 9])) < info_nce_loss(q, d, 0.1)


def test_make_epoch_examples_negatives_differ_from_gold():
    queries = [{"reviews": [{"text": f"r{i}"} for i in range(5)]} for _ in range(3)]
    ex = make_epoch_examples(queries, np.array([0, 1, 2]), np.array([[0, 5, 6], [7, 1, 8], [2, 2, 9]]),
                             depth=3, words_per_review=None, min_reviews=3, rng=random.Random(0))
    assert len(ex) == 3
    for text, gold, neg in ex:
        assert neg != gold and 3 <= len(text.split(" | ")) <= 5


def test_train_biencoder_updates_weights_and_checkpoints(tiny_bert, tmp_path):
    enc = Encoder(str(tiny_bert))
    cfg = {"finetune": {"epochs": 1, "batch_size": 2, "lr": 1e-3, "warmup_ratio": 0.0, "temperature": 0.05,
                        "hard_negative_depth": 2, "min_reviews": 1, "grad_checkpointing": False, "max_steps": 1},
           "dense": {"words_per_review": None, "query_max_tokens": 16, "item_max_tokens": 16}}
    before = [p.detach().clone() for p in enc.parameters()]
    queries = [{"reviews": [{"text": "red apple"}]}, {"reviews": [{"text": "car oil"}]}]
    train_biencoder(enc, ["red apple", "car oil", "green mug", "cup"], queries, np.array([0, 1]),
                    np.array([[2, 3], [3, 2]]), cfg, tmp_path)
    assert (tmp_path / "last.pt").exists()
    assert any(not torch.equal(a, b) for a, b in zip(before, enc.parameters()))
