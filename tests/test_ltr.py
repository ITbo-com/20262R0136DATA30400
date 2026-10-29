import numpy as np

from src.ltr import cross_val_scores, fit_ranker


def make_data(n_q=40, k=5):
    rng = np.random.default_rng(0)
    y = np.zeros((n_q, k), int)
    y[np.arange(n_q), rng.integers(0, k, n_q)] = 1
    X = np.stack([y.ravel() + rng.normal(0, 0.1, n_q * k), rng.normal(size=n_q * k)], 1)
    return X, y


def test_cross_val_scores_learn_signal():
    X, y = make_data()
    oof = cross_val_scores(X, y.ravel(), 40, 5, {"n_estimators": 20, "min_child_samples": 5}, n_folds=2)
    assert oof.shape == (40, 5) and (oof.argmax(1) == y.argmax(1)).mean() > 0.9


def test_fit_ranker_predicts_per_row():
    X, y = make_data()
    model = fit_ranker(X, y.ravel(), 40, 5, {"n_estimators": 10, "min_child_samples": 5})
    assert model.predict(X).shape == (200,)
