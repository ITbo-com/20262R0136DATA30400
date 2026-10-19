"""과제 공식 지표 Recall@k."""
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
