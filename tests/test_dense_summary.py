from scripts.dense_summary import best_epoch, pick_length


def test_best_epoch_takes_highest_recall_and_earliest_on_tie():
    history = [{"epoch": 1, "recall@10": 0.50}, {"epoch": 2, "recall@10": 0.55}, {"epoch": 3, "recall@10": 0.55}]
    assert best_epoch(history)["epoch"] == 2


def test_pick_length_prefers_shorter_when_gain_is_tiny():
    assert pick_length({256: 0.50, 384: 0.52, 512: 0.523}) == 384


def test_pick_length_takes_clear_winner():
    assert pick_length({256: 0.50, 384: 0.49, 512: 0.48}) == 256
