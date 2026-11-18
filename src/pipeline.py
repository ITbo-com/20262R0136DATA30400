"""단계 스크립트 공통 부품: 인자 파싱, 데이터 묶음(Data), 결과 캐시 경로·로드·채점·제출."""
import argparse
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import DEFAULT_CONFIG, load_config
from src.data import load_catalog, load_test, load_train
from src.pools import pool_mask
from src.runs import Run, load_run, log_metric, run_recall, save_run, write_run_submission
from src.splits import load_dev_query_ids
from src.utils import OUTPUT_DIR, SEED, STUDENT_ID, set_seed

# test_seen: test와 같은 질의를 train 정답 상품 2만 개 안에서만 찾는 목록 (test 정답의 약 절반이 train 상품)
SPLITS = ("trainpart", "dev", "test", "test_seen")
LTR_SPLITS = ("dev", "test", "test_seen")  # 재정렬·LTR까지 가는 split
# 결과 이름 → 그 결과를 만드는 스크립트 (앞 단계가 빠졌을 때 안내용)
SCRIPT_OF = {"bm25": "stage_bm25", "dense_zs": "stage_dense_zeroshot", "dense_ft": "stage_dense_finetune",
             "candidates": "stage_candidates", "rerank": "stage_reranker", "ltr": "stage_ltr", "final": "stage_ltr"}


@dataclass
class Data:
    catalog: list[dict]
    item_ids: list[str]
    queries: dict[str, list[dict]]   # split → query dict 목록
    gold_idx: dict[str, np.ndarray]  # split → 정답 상품의 카탈로그 위치 (test는 -1)
    pools: dict[str, np.ndarray]     # split → 결과로 낼 수 있는 상품 bool mask

    def query_ids(self, split: str) -> list[str]:
        return [q["query_id"] for q in self.queries[split]]

    def gold(self, split: str) -> dict[str, str]:
        return {q["query_id"]: q["item_id"] for q in self.queries[split]}


def load_data(cfg: dict, debug: bool = False, data_dir: Path | None = None,
              dev_ids: list[str] | None = None) -> Data:
    catalog, train, test = load_catalog(data_dir), load_train(data_dir), load_test(data_dir)
    dev_set = set(dev_ids if dev_ids is not None else load_dev_query_ids())
    queries = {"trainpart": [q for q in train if q["query_id"] not in dev_set],
               "dev": [q for q in train if q["query_id"] in dev_set],
               "test": test}
    # 제외 목록은 부분집합을 뽑기 전에 전체 train 기준으로 만든다
    all_train_gold = {q["item_id"] for q in train}
    trainpart_gold = {q["item_id"] for q in queries["trainpart"]}
    if debug:
        catalog, queries = _debug_subset(catalog, queries, cfg["debug"])
    queries["test_seen"] = queries["test"]
    item_ids = [item["item_id"] for item in catalog]
    pos = {iid: i for i, iid in enumerate(item_ids)}
    gold_idx = {s: np.array([pos.get(q.get("item_id"), -1) for q in qs], dtype=np.int64)
                for s, qs in queries.items()}
    exclude = cfg["pool"]["exclude_train_items"]

    def mask(excluded: set[str]) -> np.ndarray:
        return pool_mask(len(item_ids), [pos[i] for i in excluded if i in pos] if exclude else [])

    train_items = pool_mask(len(item_ids), [pos[i] for i in all_train_gold if i in pos])
    pools = {"trainpart": mask(set()), "dev": mask(trainpart_gold), "test": mask(all_train_gold),
             "test_seen": ~train_items}  # train 정답 상품만 True (exclude_train_items와 무관)
    return Data(catalog, item_ids, queries, gold_idx, pools)


def _debug_subset(catalog: list[dict], queries: dict, dcfg: dict) -> tuple[list[dict], dict]:
    """질의 일부와, 그 정답 상품을 반드시 포함하는 상품 n_items개만 남긴다 (로컬 확인용)."""
    queries = {"trainpart": queries["trainpart"][: dcfg["n_trainpart"]],
               "dev": queries["dev"][: dcfg["n_dev"]],
               "test": queries["test"][: dcfg["n_test"]]}
    keep = {q["item_id"] for s in ("trainpart", "dev") for q in queries[s]}
    others = sorted(item["item_id"] for item in catalog if item["item_id"] not in keep)
    keep |= set(random.Random(SEED).sample(others, max(0, dcfg["n_items"] - len(keep))))
    return [item for item in catalog if item["item_id"] in keep], queries


@dataclass
class Stage:
    cfg: dict
    data: Data
    debug: bool
    force: bool

    @property
    def root(self) -> Path:
        return OUTPUT_DIR / "debug" if self.debug else OUTPUT_DIR

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    @property
    def final_path(self) -> Path:
        return self.root / f"{STUDENT_ID}_final.csv"

    def model_dir(self, name: str) -> Path:
        """학습 모델·체크포인트 폴더. --force면 이전 체크포인트를 지우고 처음부터."""
        path = self.root / "models" / name
        if self.force and path.exists():
            shutil.rmtree(path)
        return path

    def run_path(self, name: str, split: str) -> Path:
        return self.cache_dir / f"{name}_{split}.npz"

    def todo(self, name: str, splits=SPLITS) -> list[str]:
        """아직 결과 파일이 없는 split 목록 (--force면 전부). 빈 목록이면 단계를 건너뛴다."""
        missing = [s for s in splits if self.force or not self.run_path(name, s).exists()]
        if not missing:
            print(f"[{name}] 결과가 이미 있어 건너뜀 (다시 계산하려면 --force)")
        elif len(missing) < len(splits):
            print(f"[{name}] 결과가 없는 split만 계산: {', '.join(missing)}")
        return missing

    def save(self, name: str, split: str, run: Run) -> None:
        save_run(run, self.run_path(name, split))

    def load(self, name: str, split: str) -> Run:
        path = self.run_path(name, split)
        if not path.exists():
            raise FileNotFoundError(f"{path} 없음: 먼저 python -m scripts.{SCRIPT_OF[name]} 를 실행하세요")
        return load_run(path)

    def evaluate(self, name: str, run: Run, ks=(10,)) -> float:
        """dev Recall@k를 출력하고 metrics.json에 기록. 첫 번째 k의 값을 돌려준다."""
        gold = self.data.gold("dev")
        values = [run_recall(run, self.data.item_ids, gold, k) for k in ks]
        for k, value in zip(ks, values):
            print(f"[{name}] dev Recall@{k} = {value:.4f}")
            log_metric(self.root / "metrics.json", f"{name}/dev_recall@{k}", value)
        return values[0]

    def submit(self, name: str, run: Run) -> Path:
        path = self.root / "submissions" / f"{name}.csv"
        write_run_submission(run, self.data.item_ids, self.data.query_ids("test"), path)
        print(f"[{name}] 제출 파일 (형식 검사 통과): {path}")
        return path


def start_stage(description: str, add_args=None, argv=None) -> tuple[Stage, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--debug", action="store_true", help="작은 부분집합으로 끝까지 빠르게 실행 (로컬 확인용)")
    parser.add_argument("--force", action="store_true", help="이미 있는 결과·체크포인트도 지우고 다시 계산")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    if add_args:
        add_args(parser)
    args = parser.parse_args(argv)
    set_seed(SEED)
    cfg = load_config(args.config, args.debug)
    return Stage(cfg, load_data(cfg, args.debug), args.debug, args.force), args
