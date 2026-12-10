from scripts.dense_summary import best_epoch, clears_min_gain, pick_length


def test_best_epoch_takes_highest_recall_and_earliest_on_tie():
    history = [{"epoch": 1, "recall@10": 0.50}, {"epoch": 2, "recall@10": 0.55}, {"epoch": 3, "recall@10": 0.55}]
    assert best_epoch(history)["epoch"] == 2


def test_pick_length_prefers_shorter_when_gain_is_tiny():
    assert pick_length({256: 0.50, 384: 0.52, 512: 0.523}) == 384


def test_pick_length_takes_clear_winner():
    assert pick_length({256: 0.50, 384: 0.49, 512: 0.48}) == 256


def test_pick_length_treats_exact_min_gain_as_real_difference():
    # R@10은 1/2000 단위 → 10건 차이 = 정확히 0.005. 부동소수 오차(0.004999…)로 "미만"이 되면 안 된다
    assert pick_length({256: 0.4955, 384: 0.5005}) == 384


def test_clears_min_gain_at_boundary():
    assert clears_min_gain(0.5005 - 0.4955)        # 정확히 0.005 → 채택
    assert not clears_min_gain(0.0045)
