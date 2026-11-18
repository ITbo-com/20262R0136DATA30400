import numpy as np

from src.merge import calibrate_offset, fit_temperature, fixed_merge, mixture_merge, offset_merge, seen_share
from src.runs import Run


def make(idx, scores):
    return Run([f"q{i}" for i in range(len(idx))], np.array(idx), np.array(scores, np.float32))


# 새 상품 목록(1~6)과 train 상품 목록(11~16): 두 목록은 겹치지 않는다
NEW = make([[1, 2, 3], [4, 5, 6]], [[3.0, 2.0, 1.0], [9.0, 1.0, 0.0]])
SEEN = make([[11, 12, 13], [14, 15, 16]], [[5.0, 4.0, 3.0], [2.0, 1.0, 0.0]])


def test_fixed_merge_takes_n_seen_from_seen_and_rest_from_new():
    out = fixed_merge(NEW, SEEN, n_seen=1, k=3)
    assert [set(row) for row in out.item_idx.tolist()] == [{11, 1, 2}, {14, 4, 5}]
    assert out.query_ids == NEW.query_ids


def test_mixture_merge_extreme_prior_fills_from_one_list():
    assert set(mixture_merge(NEW, SEEN, prior_seen=0.999, temperature=1.0, k=3).item_idx[0]) == {11, 12, 13}
    assert set(mixture_merge(NEW, SEEN, prior_seen=0.001, temperature=1.0, k=3).item_idx[0]) == {1, 2, 3}


def test_mixture_merge_puts_confident_top1_first():
    # 질의 2: 새 목록 1등이 압도적(9 vs 1) → 사전확률이 같으면 새 목록 1등이 맨 앞
    out = mixture_merge(NEW, SEEN, prior_seen=0.5, temperature=1.0, k=3)
    assert out.item_idx[1, 0] == 4
    assert (np.diff(out.scores, axis=1) <= 0).all()


def test_offset_merge_shifts_seen_scores():
    assert set(offset_merge(NEW, SEEN, offset=-10.0, k=3).item_idx[0]) == {1, 2, 3}
    assert set(offset_merge(NEW, SEEN, offset=10.0, k=3).item_idx[0]) == {11, 12, 13}


def test_calibrate_offset_hits_target_top1_share():
    n = 10
    new = make(np.arange(n * 3).reshape(n, 3), np.column_stack([np.arange(n), np.full((n, 2), -1.0)]))
    seen = make(100 + np.arange(n * 3).reshape(n, 3), np.column_stack([np.zeros(n), np.full((n, 2), -1.0)]))
    offset = calibrate_offset(new, seen, target_share=0.3)
    top1_share, _ = seen_share(offset_merge(new, seen, offset, k=3), seen)
    assert top1_share == 0.3


def test_seen_share_counts_items_from_seen_list():
    out = fixed_merge(NEW, SEEN, n_seen=1, k=3)
    top1_share, mean_seen = seen_share(out, SEEN)
    assert top1_share == 1.0      # 같은 순위면 train 목록이 먼저
    assert mean_seen == 1.0


def test_fit_temperature_prefers_sharp_when_top_is_always_gold():
    scores = np.tile([3.0, 2.0, 1.0, 0.0], (5, 1))
    labels = np.zeros_like(scores, dtype=bool)
    labels[:4, 0] = True          # 마지막 질의는 정답이 후보에 없음 → 무시
    assert fit_temperature(scores, labels, [0.1, 1.0, 10.0]) == 0.1


def test_fit_temperature_prefers_flat_when_gold_is_random():
    scores = np.tile([3.0, 2.0, 1.0, 0.0], (4, 1))
    labels = np.eye(4, dtype=bool)  # 정답 위치가 질의마다 0,1,2,3
    assert fit_temperature(scores, labels, [0.1, 1.0, 10.0]) == 10.0
