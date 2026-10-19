from src.splits import load_dev_query_ids, make_dev_split, save_dev_query_ids

IDS = [f"TR{i:05d}" for i in range(100)]


def test_dev_split_size_and_subset():
    dev = make_dev_split(IDS, n_dev=10, seed=42)
    assert len(dev) == 10
    assert len(set(dev)) == 10
    assert set(dev) <= set(IDS)


def test_dev_split_independent_of_input_order():
    assert make_dev_split(IDS, n_dev=10, seed=42) == make_dev_split(IDS[::-1], n_dev=10, seed=42)


def test_dev_split_is_sorted():
    dev = make_dev_split(IDS, n_dev=10, seed=42)
    assert dev == sorted(dev)


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "dev.txt"
    save_dev_query_ids(["TR00003", "TR00001"], path)
    assert load_dev_query_ids(path) == ["TR00003", "TR00001"]
