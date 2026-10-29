import random

import numpy as np
import torch

from src.reranker import CrossEncoder, listwise_loss, make_groups, score_candidates, train_reranker


def test_listwise_loss_prefers_positive_first():
    assert listwise_loss(torch.tensor([[5.0, 0.0, 0.0]])) < listwise_loss(torch.tensor([[0.0, 5.0, 0.0]]))


def test_make_groups_gold_first_and_fixed_size():
    queries = [{"reviews": [{"text": "a"}] * 5}] * 2
    groups = make_groups(queries, np.array([0, 1]), np.array([[0, 2, 3], [4, 1, 5]]), group_size=4, depth=3,
                         words_per_review=None, min_reviews=3, rng=random.Random(0))
    assert sorted(items[0] for _, items in groups) == [0, 1]
    for _, items in groups:
        assert len(items) == 4 and items[0] not in items[1:]


def test_train_and_score_tiny_model(tiny_cross, tmp_path):
    ce = CrossEncoder(str(tiny_cross))
    cfg = {"reranker": {"batch_queries": 2, "group_size": 3, "negative_depth": 3, "words_per_review": None,
                        "min_reviews": 1, "max_tokens": 32, "epochs": 1, "lr": 1e-3, "warmup_ratio": 0.0,
                        "max_steps": 1}}
    items = ["red apple", "car oil", "green mug", "cup"]
    queries = [{"reviews": [{"text": "red apple"}]}, {"reviews": [{"text": "car engine"}]}]
    cands = np.array([[0, 1, 2], [1, 3, 0]])
    train_reranker(ce, items, queries, np.array([0, 1]), cands, cfg, tmp_path)
    assert (tmp_path / "last.pt").exists()
    scores = score_candidates(ce, items, queries, cands, None, 32, batch_size=4)
    assert scores.shape == (2, 3) and np.isfinite(scores).all()
