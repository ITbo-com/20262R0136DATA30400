"""LightGBM LambdaMART (LTR 3): 앞 단계 점수와 feature를 모두 결합해 최종 순위를 학습한다.

LambdaMART는 '순위 지표(NDCG)를 직접 좋게 만드는 방향'으로 트리를 쌓는 learning-to-rank 모델이다.

[문제지] TODO 2곳을 채운다. 확인: python -m pytest tests/test_ltr.py
"""
import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

from src.utils import SEED


def fit_ranker(X: np.ndarray, y: np.ndarray, n_q: int, k: int, params: dict) -> lgb.LGBMRanker:
    """행은 질의별로 k개씩 붙어 있어야 한다.

    할 일: lgb.LGBMRanker(objective="lambdarank", random_state=SEED, deterministic=True, force_row_wise=True,
          verbose=-1, **params)를 만들고 fit(X, y, group=[k] * n_q).
    생각해 볼 것: group 인자가 없으면 모델이 무엇을 모르게 되는가?
    """
    raise NotImplementedError("TODO: fit_ranker")


def cross_val_scores(X: np.ndarray, y: np.ndarray, n_q: int, k: int, params: dict, n_folds: int) -> np.ndarray:
    """질의 단위 GroupKFold로 out-of-fold 점수 [n_q, k]: 각 질의는 자기를 보지 않은 모델이 채점한다.

    할 일:
      1. 행마다 질의 번호 qid = np.repeat(np.arange(n_q), k)
      2. GroupKFold(n_splits=n_folds).split(X, y, groups=qid)의 fold마다
         train 행으로 fit_ranker(질의 수 = len(train 행) // k) → valid 행 예측을 oof에 채운다.
      3. oof.reshape(n_q, k)
    생각해 볼 것: 행 단위로 무작위로 나누면 무엇이 잘못되는가?
    """
    raise NotImplementedError("TODO: cross_val_scores")


def feature_importance(model: lgb.LGBMRanker, names: list[str]) -> list[tuple[str, float]]:
    """gain 기준 feature 중요도 (보고서용), 큰 순서."""
    gains = model.booster_.feature_importance(importance_type="gain")
    return sorted(zip(names, gains.tolist()), key=lambda x: -x[1])
