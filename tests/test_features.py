import numpy as np

from src.features import build_features, item_text_info, labels, run_features, text_features
from src.runs import Run

CATALOG = [{"title": "Hawaiian Shower Curtain", "store": "Aloha", "features": "", "description": ""},
           {"title": "Steel Pan", "store": "Acme", "features": "", "description": "x"}]
QUERIES = [{"reviews": [{"text": "Love this aloha shower curtain"}]}]
CANDS = Run(["q"], np.array([[0, 1]]), np.array([[0.5, 0.4]]))


def test_run_features_missing_item_is_nan_with_last_rank():
    cands = Run(["q"], np.array([[5, 7]]), np.zeros((1, 2)))
    run = Run(["q"], np.array([[7, 9, 3]]), np.array([[3.0, 2.0, 1.0]]))
    f = run_features(cands, run)
    assert np.isnan(f[0, 0]) and f[0, 1] == 4
    assert np.allclose(f[1], [3.0, 1, 0.0])


def test_text_features():
    f = text_features(CANDS, QUERIES, item_text_info(CATALOG))
    assert f[0, 0] == 1 and np.isclose(f[0, 1], 2 / 3) and f[0, 3] == 1
    assert f[1, 0] == 0 and f[1, 1] == 0 and f[1, 3] == 0


def test_build_features_shape_and_labels():
    runs = {"bm25": Run(["q"], np.array([[1, 0]]), np.array([[2.0, 1.0]]))}
    X, names = build_features(CANDS, runs, QUERIES, item_text_info(CATALOG))
    assert X.shape == (2, len(names)) and len(set(names)) == len(names)
    assert labels(CANDS, np.array([1])).tolist() == [0, 1]
