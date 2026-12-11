"""재순위화 단계 스크립트들이 주고받는 파일의 이름 규칙 + 모델 이름 + --debug 설정 (한 곳에서만 정한다).

hybrid → outputs/candidates/ → rerank_train → outputs/models/, outputs/rerank/ → rerank_tune → rerank_choice.json
→ rerank_predict → outputs/rerank/, outputs/submissions/
"""
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.hybrid_files import candidate_path, tag
from src.retrieval import load_run
from src.train_rerank import RerankConfig
from src.utils import OUTPUT_DIR, require

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"   # MS MARCO로만 학습 (모델 카드 2026-12-11 확인, Apache-2.0)
KS = (100, 200, 300)   # 재순위화 깊이 후보 (rerank_tune이 dev에서 고른다)
EPOCH_K = 100          # epoch 고르기: dev 후보 상위 100을 cross-encoder만으로(α = 1) 다시 줄 세운 R@10
assert EPOCH_K in KS, "rerank_tune 검산 ②는 K = EPOCH_K 줄이 있어야 한다"
# --debug: 흐름만 확인 (로컬 CPU에서 몇 분). 입력을 128토큰으로 줄이고 그룹도 작게
DEBUG_CONFIG = {"epochs": 1, "queries_per_step": 2, "group_size": 4, "max_len": 128, "review_share": 64}


def make_config(layout: str, debug: bool, epochs: int | None = None) -> RerankConfig:
    """학습·예측이 같은 설정(특히 max_len, review_share)을 쓰도록 한 곳에서 만든다.
    --debug면 DEBUG_CONFIG가 epochs 인자보다 우선한다 (full --debug도 1 epoch)."""
    cfg = RerankConfig(layout=layout)
    if epochs is not None:
        cfg = replace(cfg, epochs=epochs)
    if debug:
        cfg = replace(cfg, **DEBUG_CONFIG)   # 없는 필드 이름(오타)이면 TypeError
    return cfg


def model_dir(layout: str, data: str, debug: bool) -> Path:
    """학습한 모델 폴더. 예: outputs/models/rerank_joint_trainpart"""
    return OUTPUT_DIR / "models" / tag(f"rerank_{layout}_{data}", debug)


def score_path(layout: str, model_data: str, split: str, debug: bool) -> Path:
    """cross-encoder 점수 파일. 예: outputs/rerank/rerank_single_trainpart_dev.npz"""
    return OUTPUT_DIR / "rerank" / f"{tag(f'rerank_{layout}_{model_data}_{split}', debug)}.npz"


def train_metrics_path(layout: str, data: str, debug: bool) -> Path:
    """rerank_train 기록. trainpart → rerank_joint.json, full → rerank_joint_full.json"""
    if data not in ("trainpart", "full"):
        raise ValueError(f"data는 trainpart|full: {data!r}")
    name = f"rerank_{layout}" + ("_full" if data == "full" else "")
    return OUTPUT_DIR / "metrics" / f"{tag(name, debug)}.json"


def predict_metrics_path(layout: str, model_data: str, debug: bool) -> Path:
    """rerank_predict 기록. 예: outputs/metrics/rerank_predict_joint_trainpart.json"""
    return OUTPUT_DIR / "metrics" / f"{tag(f'rerank_predict_{layout}_{model_data}', debug)}.json"


def stale_markers(layout: str, data: str, debug: bool) -> list[Path]:
    """이 학습을 다시 하면 무효가 되는 완료 표시 (rerank_dev.sh·rerank_test.sh가 보고 건너뛰는 JSON).

    trainpart → 자기 기록 + 그 모델의 test 예측 + full 학습(epoch 수를 trainpart 기록에서 읽음)·full 예측
    full      → 자기 기록 + full 예측
    """
    markers = [train_metrics_path(layout, data, debug), predict_metrics_path(layout, data, debug)]
    if data == "trainpart":
        markers += [train_metrics_path(layout, "full", debug), predict_metrics_path(layout, "full", debug)]
    return markers


def tune_path(debug: bool) -> Path:
    return OUTPUT_DIR / "metrics" / f"{tag('rerank_tune', debug)}.csv"


def choice_path(debug: bool) -> Path:
    return OUTPUT_DIR / "metrics" / f"{tag('rerank_choice', debug)}.json"


def submission_name(layout: str, model_data: str, fused: bool, debug: bool) -> str:
    """Kaggle 파일 이름. 예: rerank_joint (trainpart 모델, α = 1), rerank_single_full_fused (full 모델, 고른 α)"""
    if model_data not in ("trainpart", "full"):
        raise ValueError(f"data는 trainpart|full: {model_data!r}")
    name = f"rerank_{layout}" + ("_full" if model_data == "full" else "") + ("_fused" if fused else "")
    return tag(name, debug)


def load_candidates(split: str, queries: list[dict], debug: bool, depth: int) -> tuple[np.ndarray, np.ndarray]:
    """하이브리드 후보 파일 → (rows, scores)의 상위 depth개. 없거나 얕으면 무엇을 실행할지 알려 주고 멈춘다."""
    how = ("python -m scripts.hybrid" + (" --debug" if debug else "")
           + "  (trainpart 후보·깊이 300은 scripts/rerank_dev.sh의 준비 단계가 만든다)")
    path = require(candidate_path(split, debug), how)
    rows, scores = load_run(path, [q["query_id"] for q in queries])
    if rows.shape[1] < depth:
        raise SystemExit(f"{path}: 후보 깊이 {rows.shape[1]} < 필요한 {depth}\n먼저 실행: {how}")
    return rows[:, :depth], scores[:, :depth]
