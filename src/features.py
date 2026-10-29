"""LTR feature: 질의-후보 쌍마다 각 단계의 점수·순위 + 카테고리 일치도 + 텍스트 단서.

[문제지] TODO 2곳을 채운다. 확인: python -m pytest tests/test_features.py
"""
import numpy as np

from src.bm25 import tokenize
from src.category import category_features
from src.data import clean_text
from src.runs import Run
from src.text import item_text

RUN_FEATURES = ("score", "rank", "gap")
CATEGORY_FEATURES = ("cat_same", "cat_same_top", "cat_argmax_eq")
TEXT_FEATURES = ("store_in_reviews", "title_overlap", "item_len", "desc_empty")


def run_features(cands: Run, run: Run) -> np.ndarray:
    """후보마다 [이 Run의 점수, 순위, 질의 1등 점수와의 차이] → [n_q × k, 3] float32.

    할 일 (질의 i, 후보 c마다):
      - 후보 상품이 run.item_idx[i] 안에 있으면 (점수, 순위(1부터), 점수 − run.scores[i, 0])
      - 없으면 (NaN, run의 k + 1, NaN)    ← LightGBM은 NaN을 '없음'으로 따로 다룬다
    힌트: 질의마다 {상품: 순위} dict를 만들면 빠르다.
    확인: 후보 [5, 7], run [7, 9, 3] 점수 [3, 2, 1] → [[nan, 4, nan], [3, 1, 0]]
    """
    raise NotImplementedError("TODO: run_features")


def item_text_info(catalog: list[dict]) -> dict:
    """상품 쪽 텍스트 단서를 미리 계산 (title 토큰, store 소문자, 텍스트 길이, description 빈칸 여부)."""
    return {"title_tokens": [set(tokenize(clean_text(it.get("title") or ""))) for it in catalog],
            "store": [clean_text(it.get("store") or "").lower() for it in catalog],
            "length": np.array([len(item_text(it).split()) for it in catalog], np.float32),
            "desc_empty": np.array([not (it.get("description") or "").strip() for it in catalog], np.float32)}


def text_features(cands: Run, queries: list[dict], items: dict) -> np.ndarray:
    """후보마다 [store 이름이 리뷰에 등장, title 단어 중 리뷰에 나온 비율, 상품 텍스트 길이, description 빈칸].

    할 일 (질의마다 리뷰 5개를 clean_text로 이어 붙인 raw를 만들고):
      - store_in_reviews: store 이름(소문자, 3글자 이상)이 raw.lower() 안에 그대로 있으면 1
      - title_overlap: |title 토큰 ∩ tokenize(raw)| / |title 토큰|  (title 토큰이 없으면 0)
      - item_len, desc_empty: items에서 그대로
    결과 모양: [n_q × k, 4]
    """
    raise NotImplementedError("TODO: text_features")


def build_features(cands: Run, runs: dict[str, Run], queries: list[dict], items: dict,
                   category: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, list[str]]:
    """[n_q × k, n_features] 행렬과 feature 이름. category = (질의 확률, 상품 확률, 최상위 분류 행렬)."""
    blocks = [run_features(cands, cands)]
    names = [f"rrf_{f}" for f in RUN_FEATURES]
    for name, run in runs.items():
        blocks.append(run_features(cands, run))
        names += [f"{name}_{f}" for f in RUN_FEATURES]
    if category is not None:
        q_proba, i_proba, top = category
        n_q, k = cands.item_idx.shape
        blocks.append(category_features(q_proba, i_proba, top, np.repeat(np.arange(n_q), k), cands.item_idx.ravel()))
        names += list(CATEGORY_FEATURES)
    blocks.append(text_features(cands, queries, items))
    names += list(TEXT_FEATURES)
    return np.hstack(blocks), names


def labels(cands: Run, gold_idx: np.ndarray) -> np.ndarray:
    """후보가 정답이면 1, 아니면 0 ([n_q × k])."""
    return (cands.item_idx == gold_idx[:, None]).ravel().astype(int)
