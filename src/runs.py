"""Run(질의별 상위 k개 검색 결과)의 저장·로드, dev 채점, 재정렬, 제출 파일, metrics 기록."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.evaluate import recall_at_k
from src.submission import validate_submission, write_submission
from src.utils import TOP_K


@dataclass
class Run:
    query_ids: list[str]
    item_idx: np.ndarray  # [n_q, k] 카탈로그 위치, 점수 내림차순
    scores: np.ndarray    # [n_q, k]


def save_run(run: Run, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, query_ids=np.array(run.query_ids), item_idx=run.item_idx.astype(np.int32),
             scores=run.scores.astype(np.float32))


def load_run(path: Path) -> Run:
    with np.load(path) as z:
        return Run(z["query_ids"].tolist(), z["item_idx"].astype(np.int64), z["scores"])


def rerank_run(run: Run, scores: np.ndarray) -> Run:
    """같은 후보를 새 점수(scores, run.item_idx와 같은 모양)로 내림차순 재정렬."""
    order = np.argsort(-scores, axis=1, kind="stable")
    return Run(run.query_ids, np.take_along_axis(run.item_idx, order, 1), np.take_along_axis(scores, order, 1))


def run_to_predictions(run: Run, item_ids: list[str], k: int = TOP_K) -> dict[str, list[str]]:
    return {qid: [item_ids[j] for j in row[:k]] for qid, row in zip(run.query_ids, run.item_idx)}


def run_recall(run: Run, item_ids: list[str], gold: dict[str, str], k: int = TOP_K) -> float:
    return recall_at_k(run_to_predictions(run, item_ids, k), gold, k)


def write_run_submission(run: Run, item_ids: list[str], query_ids: list[str], path: Path) -> None:
    """query_ids(test 순서)대로 상위 10개를 쓰고 바로 형식 검사."""
    write_submission(run_to_predictions(run, item_ids), query_ids, path)
    validate_submission(path, query_ids, set(item_ids))


def log_metric(path: Path, name: str, value: float) -> None:
    """보고서 표를 만들 수 있게 metrics.json에 누적 기록."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[name] = round(float(value), 5)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
