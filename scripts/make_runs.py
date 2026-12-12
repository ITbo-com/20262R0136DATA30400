"""순위표(run) 파일 만들기 (CPU, 스펙 5절): 검색기마다 질의별 상위 1000개의 catalog 행 번호와 원래 점수.

  BM25 3종: bm25 (기본) / bm25_title3 (제목×3) / bm25plus (제목×3 + 리뷰 IDF)
  Dense: scripts.dense_encode가 저장한 벡터의 내적 (dev·trainpart = trainpart 모델 벡터끼리, test = full 모델 벡터끼리)
  trainpart 18,000건 (재순위화 학습의 오답 후보용, 재순위화 스펙 3절): Dense + 후보 설정의 BM25(scripts/hybrid.py)만

실행: python -m scripts.make_runs [--bm25-only] [--trainpart-only] [--dense <run>] [--debug]   (CPU 약 12분)
  --trainpart-only : trainpart 순위표만 (dev·test 순위표가 이미 있을 때, 약 2분)
결과: outputs/runs/<검색기>_<dev|test|trainpart>.npz, dev·trainpart 단독 점수는 화면에
"""
import argparse
import time

import numpy as np

from scripts.dense_train import load_splits
from scripts.hybrid import CANDIDATE_PARAMS
from scripts.hybrid_files import DENSE_RUN, embedding_path, run_path, tag
from src.bm25 import BM25
from src.dense import search
from src.evaluate import gold_rows, recall_at_k_rows
from src.retrieval import load_embeddings, save_run
from src.review_doc import attach_reviews
from src.text import item_text, query_text
from src.utils import SEED, require, set_seed

DEPTH = 1000   # 질의마다 남길 등수 (BM25 R@1000 0.9745)

# BM25 종류. k1, b는 scripts.bm25plus_tune의 "최종 선택"을 옮겨 적는다 (기본 BM25는 scripts/bm25.py와 같은 값)
BM25_VARIANTS = {
    "bm25": {"title_repeat": 1, "review_idf": False, "k1": 3.0, "b": 1.0},
    "bm25_title3": {"title_repeat": 3, "review_idf": False, "k1": 4.0, "b": 1.0},   # bm25plus_tune: R@10 0.5125 vs (3.0, 1.0) 0.5060
    "bm25plus": {"title_repeat": 3, "review_idf": True, "k1": 3.0, "b": 1.0},
}
# 검색할 split → 그 split의 질의 벡터를 만든 모델. 같은 모델이 만든 상품·질의 벡터끼리만 짝짓는다 (벡터 공간이 다름)
DENSE_MODEL = {"dev": "trainpart", "trainpart": "trainpart", "test": "full"}
TRAINPART_BM25 = CANDIDATE_PARAMS["bm25"]   # trainpart 순위표는 후보를 만들 때 쓰는 BM25만 있으면 된다


def fit_bm25(variant: dict, catalog: list[dict], reviews: tuple[np.ndarray, list[str]] | None = None) -> BM25:
    """BM25 종류 설정 → 상품 문서로 색인한 BM25 (리뷰 IDF는 split마다 따로 fit_query_idf).

    reviews = (catalog 행 번호, 리뷰 묶음): 주면 그 상품들의 문서 뒤에 예전 리뷰를 붙여 색인한다 (src.review_doc).
    """
    docs = [item_text(item, title_repeat=variant["title_repeat"]) for item in catalog]
    if reviews is not None:
        docs = attach_reviews(docs, *reviews)
    return BM25(k1=variant["k1"], b=variant["b"]).fit(docs)


def idf_reviews(split: str, trainpart: list[dict], dev: list[dict]) -> list[dict]:
    """리뷰 IDF를 셀 train 질의들 = 검색할 질의 자신은 뺀다 (모의고사 dev를 수능 test와 같은 조건으로).

    dev → trainpart 18,000건, test → train 20,000건 전부,
    trainpart → trainpart 18,000건 (dev와 같은 재료). 검색하는 질의 자신의 리뷰도 들어가 그 질의 단어들의 리뷰 빈도가 1씩 커진다
    → 드문 단어의 가중치가 최대 약 10% 줄지만, 2,000건 표본에서 자기 리뷰를 정확히 뺀 IDF와 비교해 상위 10 겹침 99.4%,
    R@10 차이 0.0015 (2026-12-11 측정) → 학습 오답 후보용으로는 무시
    """
    if split in ("dev", "trainpart"):
        return trainpart
    if split == "test":
        return trainpart + dev
    raise ValueError(f"split은 dev, test, trainpart 중 하나: {split!r}")


def bm25_splits(trainpart_only: bool) -> dict[str, tuple[str, ...]]:
    """BM25 종류 → 순위표를 만들 split들. trainpart는 후보 설정의 BM25(TRAINPART_BM25)만."""
    if trainpart_only:
        return {TRAINPART_BM25: ("trainpart",)}
    return {name: ("dev", "test") + (("trainpart",) if name == TRAINPART_BM25 else ()) for name in BM25_VARIANTS}


def write_bm25_runs(name: str, catalog: list[dict], trainpart: list[dict], dev: list[dict], test: list[dict],
                    depth: int, debug: bool, splits: tuple[str, ...] = ("dev", "test")) -> dict[str, np.ndarray]:
    """BM25 종류 하나 → splits의 순위표 파일. 채점용으로 split별 rows를 돌려준다."""
    variant = BM25_VARIANTS[name]
    bm25 = fit_bm25(variant, catalog)
    queries_of = {"dev": dev, "test": test, "trainpart": trainpart}
    out = {}
    for split in splits:
        if variant["review_idf"]:   # split마다 다른 리뷰로 센다
            bm25.fit_query_idf([query_text(q) for q in idf_reviews(split, trainpart, dev)])
        queries = queries_of[split]
        rows, scores = bm25.search([query_text(q) for q in queries], k=depth)
        save_run(run_path(tag(name, debug), split), rows, scores, [q["query_id"] for q in queries])
        out[split] = rows
    return out


def write_dense_runs(dense: str, item_id_list: list[str], queries: dict[str, list[dict]],
                     depth: int, hint: str) -> dict[str, np.ndarray]:
    """Dense 벡터 파일 → queries의 split마다 순위표 파일 (dense = 파일 이름 그대로, debug면 _debug가 붙은 이름).

    split별 rows를 돌려준다.
    """
    out = {}
    for split, qs in queries.items():
        model_data = DENSE_MODEL[split]
        qids = [q["query_id"] for q in qs]
        item_embs = load_embeddings(require(embedding_path(dense, model_data, "items"), hint), item_id_list)
        query_embs = load_embeddings(require(embedding_path(dense, model_data, split), hint), qids)
        rows, scores = search(query_embs, item_embs, depth)
        save_run(run_path(dense, split), rows, scores, qids)
        out[split] = rows
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="순위표 파일 만들기")
    p.add_argument("--bm25-only", action="store_true", help="Dense 벡터 없이 BM25 순위표만")
    p.add_argument("--trainpart-only", action="store_true", help="재순위화 오답용 trainpart 순위표만")
    p.add_argument("--dense", default=DENSE_RUN, help="Dense 결과 이름 (scripts.dense_encode의 --run)")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    catalog, trainpart, dev, test = load_splits(args.debug)
    item_id_list = [item["item_id"] for item in catalog]
    depth = min(DEPTH, len(catalog))   # --debug의 작은 catalog에서도 동작하게
    queries_of = {"dev": dev, "test": test, "trainpart": trainpart}
    rows_of = {}   # (검색기, split) → rows. 화면에 점수를 낼 dev·trainpart만 (test는 정답이 없고 메모리만 큼)

    # Dense 먼저: 벡터 파일이 없으면 BM25에 10분을 쓰기 전에 바로 멈춘다
    if not args.bm25_only:
        dense_splits = ("trainpart",) if args.trainpart_only else ("dev", "test", "trainpart")
        hint = f"python -m scripts.dense_encode --run {args.dense}" + (" --debug" if args.debug else "")
        rows = write_dense_runs(tag(args.dense, args.debug), item_id_list,
                                {split: queries_of[split] for split in dense_splits}, depth, hint)
        rows_of.update({(args.dense, s): r for s, r in rows.items() if s != "test"})
    for name, splits in bm25_splits(args.trainpart_only).items():
        start = time.time()
        rows = write_bm25_runs(name, catalog, trainpart, dev, test, depth, args.debug, splits)
        rows_of.update({(name, s): r for s, r in rows.items() if s != "test"})
        print(f"[{name}] 순위표 저장: {', '.join(splits)} ({(time.time() - start) / 60:.1f}분)")

    for split in ("dev", "trainpart"):
        note = " — Dense는 학습 때 본 질의라 부풀려짐" if split == "trainpart" and (args.dense, "trainpart") in rows_of else ""
        mine = {name: r for (name, s), r in rows_of.items() if s == split}
        if not mine:
            continue
        gold = gold_rows(queries_of[split], item_id_list)
        print(f"{split} 단독 점수 ({len(gold):,}건){note}:")
        for name, rows in mine.items():
            print(f"  {name:20s} R@10 {recall_at_k_rows(rows, gold, 10):.4f}, R@100 {recall_at_k_rows(rows, gold, 100):.4f}")


if __name__ == "__main__":
    main()
