import random

from scripts.dummy_baseline import random_predictions

CATALOG = [f"I{i:05d}" for i in range(100)]


def test_random_predictions_shape():
    preds = random_predictions(["q1", "q2"], CATALOG, k=10, rng=random.Random(42))
    assert list(preds) == ["q1", "q2"]
    for items in preds.values():
        assert len(items) == 10
        assert len(set(items)) == 10
        assert set(items) <= set(CATALOG)


def test_random_predictions_deterministic():
    a = random_predictions(["q1"], CATALOG, k=10, rng=random.Random(42))
    b = random_predictions(["q1"], CATALOG, k=10, rng=random.Random(42))
    assert a == b
