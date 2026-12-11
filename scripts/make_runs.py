"""순위표(run) 파일 만들기 (CPU, 스펙 5절): 검색기마다 질의별 상위 1000개의 catalog 행 번호와 원래 점수.

  BM25 3종: bm25 (기본) / bm25_title3 (제목×3) / bm25plus (제목×3 + 리뷰 IDF)
  Dense: scripts.dense_encode가 저장한 벡터의 내적 (dev = trainpart 모델 벡터끼리, test = full 모델 벡터끼리)

실행: python -m scripts.make_runs [--bm25-only] [--dense <run>] [--debug]   (CPU 약 10분)
결과: outputs/runs/<검색기>_<dev|test>.npz, dev 단독 점수는 화면에
"""
import argparse
import time

import numpy as np

from scripts.dense_train import load_splits
from scripts.hybrid_files import DENSE_RUN, embedding_path, run_path, tag
from src.bm25 import BM25
from src.dense import search
from src.evaluate import gold_rows, recall_at_k_rows
from src.retrieval import load_embeddings, save_run
from src.text import item_text, query_text
from src.utils import SEED, require, set_seed

DEPTH = 1000   # 질의마다 남길 등수 (BM25 R@1000 0.9745)

# BM25 종류. k1, b는 scripts.bm25plus_tune의 "최종 선택"을 옮겨 적는다 (기본 BM25는 scripts/bm25.py와 같은 값)
BM25_VARIANTS = {
    "bm25": {"title_repeat": 1, "review_idf": False, "k1": 3.0, "b": 1.0},
    "bm25_title3": {"title_repeat": 3, "review_idf": False, "k1": 4.0, "b": 1.0},   # bm25plus_tune: R@10 0.5125 vs (3.0, 1.0) 0.5060
    "bm25plus": {"title_repeat": 3, "review_idf": True, "k1": 3.0, "b": 1.0},
}
# (검색할 split, 그 split의 벡터를 만든 모델): 같은 모델이 만든 상품·질의 벡터끼리만 짝짓는다 (벡터 공간이 다름)
DENSE_PAIRS = (("dev", "trainpart"), ("test", "full"))


def fit_bm25(variant: dict, catalog: list[dict]) -> BM25:
    """BM25 종류 설정 → 상품 문서로 색인한 BM25 (리뷰 IDF는 split마다 따로 fit_query_idf)."""
    docs = [item_text(item, title_repeat=variant["title_repeat"]) for item in catalog]
    return BM25(k1=variant["k1"], b=variant["b"]).fit(docs)


def idf_reviews(split: str, trainpart: list[dict], dev: list[dict]) -> list[dict]:
    """리뷰 IDF를 셀 train 질의들 = 검색할 질의 자신은 뺀다 (모의고사 dev를 수능 test와 같은 조건으로).

    dev → trainpart 18,000건, test → train 20,000건 전부.
    """
    if split == "dev":
        return trainpart
    if split == "test":
        return trainpart + dev
    raise ValueError(f"split은 dev 또는 test: {split!r}")


def write_bm25_runs(name: str, catalog: list[dict], trainpart: list[dict], dev: list[dict],
                    test: list[dict], depth: int, debug: bool) -> np.ndarray:
    """BM25 종류 하나 → dev, test 순위표 파일. 채점용으로 dev 순위표의 rows를 돌려준다."""
    variant = BM25_VARIANTS[name]
    bm25 = fit_bm25(variant, catalog)
    dev_rows = None
    for split, queries in (("dev", dev), ("test", test)):
        if variant["review_idf"]:   # split마다 다른 리뷰로 센다
            bm25.fit_query_idf([query_text(q) for q in idf_reviews(split, trainpart, dev)])
        rows, scores = bm25.search([query_text(q) for q in queries], k=depth)
        save_run(run_path(tag(name, debug), split), rows, scores, [q["query_id"] for q in queries])
        if split == "dev":
            dev_rows = rows
    return dev_rows


def write_dense_runs(dense: str, item_id_list: list[str], queries: dict[str, list[dict]],
                     depth: int, hint: str) -> np.ndarray:
    """Dense 벡터 파일 → 순위표 파일 (dense = 파일 이름 그대로, debug면 _debug가 붙은 이름). dev rows를 돌려준다."""
    dev_rows = None
    for split, model_data in DENSE_PAIRS:
        qids = [q["query_id"] for q in queries[split]]
        item_embs = load_embeddings(require(embedding_path(dense, model_data, "items"), hint), item_id_list)
        query_embs = load_embeddings(require(embedding_path(dense, model_data, split), hint), qids)
        rows, scores = search(query_embs, item_embs, depth)
        save_run(run_path(dense, split), rows, scores, qids)
        if split == "dev":
            dev_rows = rows
    return dev_rows


def main() -> None:
    p = argparse.ArgumentParser(description="순위표 파일 만들기")
    p.add_argument("--bm25-only", action="store_true", help="Dense 벡터 없이 BM25 순위표만")
    p.add_argument("--dense", default=DENSE_RUN, help="Dense 결과 이름 (scripts.dense_encode의 --run)")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    catalog, trainpart, dev, test = load_splits(args.debug)
    item_id_list = [item["item_id"] for item in catalog]
    depth = min(DEPTH, len(catalog))   # --debug의 작은 catalog에서도 동작하게
    dev_rows = {}

    # Dense 먼저: 벡터 파일이 없으면 BM25에 10분을 쓰기 전에 바로 멈춘다
    if not args.bm25_only:
        hint = f"python -m scripts.dense_encode --run {args.dense}" + (" --debug" if args.debug else "")
        dev_rows[args.dense] = write_dense_runs(tag(args.dense, args.debug), item_id_list,
                                                {"dev": dev, "test": test}, depth, hint)
    for name in BM25_VARIANTS:
        start = time.time()
        dev_rows[name] = write_bm25_runs(name, catalog, trainpart, dev, test, depth, args.debug)
        print(f"[{name}] 순위표 저장 ({(time.time() - start) / 60:.1f}분)")

    gold = gold_rows(dev, item_id_list)
    print(f"dev 단독 점수 ({len(dev):,}건):")
    for name, rows in dev_rows.items():
        print(f"  {name:20s} R@10 {recall_at_k_rows(rows, gold, 10):.4f}, R@100 {recall_at_k_rows(rows, gold, 100):.4f}")


if __name__ == "__main__":
    main()
