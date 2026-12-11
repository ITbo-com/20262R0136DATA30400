"""하이브리드 단계 스크립트들이 주고받는 파일의 이름 규칙 + 사용할 Dense 모델 (한 곳에서만 정한다).

dense_encode → outputs/embeddings/  →  make_runs → outputs/runs/  →  hybrid_tune, hybrid → outputs/candidates/
"""
from pathlib import Path

from src.utils import OUTPUT_DIR

# 하이브리드에 쓸 Dense 학습 결과 이름 (scripts.dense_train.run_name 규칙).
# 증강 모델로 정해지면 "dense_listwise_384_aug"처럼 여기 한 곳만 바꾼다.
DENSE_RUN = "dense_listwise_384"


def tag(name: str, debug: bool) -> str:
    """--debug 실행의 결과는 이름 끝에 _debug를 붙여 진짜 결과와 섞이지 않게 한다."""
    return f"{name}_debug" if debug else name


def embedding_path(run: str, model_data: str, what: str) -> Path:
    """Dense 벡터 파일. model_data = trainpart|full (만든 모델), what = items|dev|test|trainpart.

    예: outputs/embeddings/dense_listwise_384_trainpart_items.npz
    """
    return OUTPUT_DIR / "embeddings" / f"{run}_{model_data}_{what}.npz"


def run_path(name: str, split: str) -> Path:
    """순위표 파일. 예: outputs/runs/bm25plus_dev.npz"""
    return OUTPUT_DIR / "runs" / f"{name}_{split}.npz"


def candidate_path(split: str, debug: bool) -> Path:
    """재순위화·LTR이 읽을 후보 파일. 예: outputs/candidates/hybrid_test.npz"""
    return OUTPUT_DIR / "candidates" / f"{tag('hybrid', debug)}_{split}.npz"
