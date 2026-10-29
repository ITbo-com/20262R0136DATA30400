import numpy as np
import pytest

from src.candidates import rrf_fuse
from src.runs import Run


def test_rrf_scores_and_order():
    a = Run(["q"], np.array([[1, 2, 3]]), np.zeros((1, 3)))
    b = Run(["q"], np.array([[2, 4, 1]]), np.zeros((1, 3)))
    fused = rrf_fuse([a, b], k_rrf=60, topk=3)
    # 2: 1/62+1/61, 1: 1/61+1/63, 4: 1/62, 3: 1/63
    assert fused.item_idx.tolist() == [[2, 1, 4]]
    assert np.isclose(fused.scores[0, 0], 1 / 62 + 1 / 61)


def test_keep_top_guarantees_each_runs_best_items():
    a = Run(["q"], np.array([[9, 1, 2, 3]]), np.zeros((1, 4)))  # 9는 a에서만 1등
    b = Run(["q"], np.array([[1, 2, 3, 4]]), np.zeros((1, 4)))
    c = Run(["q"], np.array([[2, 1, 3, 4]]), np.zeros((1, 4)))
    assert 9 not in rrf_fuse([a, b, c], topk=3).item_idx[0]  # RRF만 쓰면 3(세 결과 모두 3~4등)에 밀려 빠짐
    kept = rrf_fuse([a, b, c], topk=3, keep_top=1)
    assert kept.item_idx[0].tolist() == [1, 2, 9]  # 결과마다 1등은 보장, 순서는 RRF 점수순


def test_rrf_rejects_different_query_order():
    a = Run(["q1", "q2"], np.zeros((2, 2), int), np.zeros((2, 2)))
    b = Run(["q2", "q1"], np.zeros((2, 2), int), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        rrf_fuse([a, b], topk=1)
