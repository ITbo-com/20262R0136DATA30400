import numpy as np

from src.category import CategoryClassifier, category_features, top_level_matrix

TAX = ["A > x", "A > y", "B > z"]


def test_classifier_predicts_and_aligns_to_taxonomy():
    texts = ["red apple", "green apple", "car engine", "car oil"] * 3
    labels = ["A > x", "A > x", "B > z", "B > z"] * 3
    clf = CategoryClassifier(TAX, max_features=100, C=10.0).fit(texts, labels)
    p = clf.predict_proba(["apple pie", "engine oil"])
    assert p.shape == (2, 3) and np.allclose(p.sum(1), 1)
    assert p[0].argmax() == 0 and p[1].argmax() == 2
    assert (p[:, 1] == 0).all()  # 학습에 없던 카테고리는 0


def test_top_level_matrix():
    assert top_level_matrix(TAX).tolist() == [[1, 0], [1, 0], [0, 1]]


def test_category_features():
    q = np.array([[0.5, 0.5, 0.0]], np.float32)
    items = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], np.float32)
    f = category_features(q, items, top_level_matrix(TAX), np.array([0, 0]), np.array([0, 1]))
    assert np.allclose(f, [[0.5, 1.0, 0.0], [0.0, 0.0, 0.0]])
