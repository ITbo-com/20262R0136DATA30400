"""과제 공식 지표 Recall@k."""
import numpy as np

from src.utils import TOP_K


def recall_at_k(predictions: dict[str, list[str]], gold: dict[str, str], k: int = TOP_K) -> float:
    """gold의 각 query에 대해 상위 k개 예측 안에 정답이 있는 비율.

    예측이 빠진 query가 있으면 KeyError — 조용히 0점 처리해 실수를 숨기지 않기 위함.
    """
    missing = [qid for qid in gold if qid not in predictions]
    if missing:
        raise KeyError(f"예측이 없는 query {len(missing)}개 (예: {missing[:3]})")
    hits = sum(gold[qid] in predictions[qid][:k] for qid in gold)
    return hits / len(gold)


def gold_rows(queries: list[dict], item_id_list: list[str]) -> np.ndarray:
    """질의마다 정답 상품의 catalog 행 번호 [질의 수] (item_id_list = catalog 순서)."""
    row_of = {iid: i for i, iid in enumerate(item_id_list)}
    return np.array([row_of[q["item_id"]] for q in queries], dtype=np.int64)


def recall_at_k_rows(rows: np.ndarray, gold: np.ndarray, k: int = TOP_K) -> float:
    """행 번호로 바로 계산하는 Recall@k (item_id로 바꾸지 않아 빠르다).

    rows: [질의 수 × 깊이] 질의마다 1등부터의 catalog 행 번호, gold: [질의 수] 정답 행 번호.
    rows와 gold는 같은 질의 순서여야 한다 (ID가 아니라 줄 순서로 맞춘다).
    """
    if rows.ndim != 2 or rows.shape[0] != len(gold) or len(gold) == 0:
        raise ValueError(f"rows {rows.shape}, gold {len(gold)}개: 질의 수가 같고 1개 이상이어야 함")
    if not 1 <= k <= rows.shape[1]:
        raise ValueError(f"k는 1 이상 순위표 깊이({rows.shape[1]}) 이하여야 함: {k}")
    return float((rows[:, :k] == gold[:, None]).any(axis=1).mean())
