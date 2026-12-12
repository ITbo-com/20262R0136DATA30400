"""예전 리뷰 붙이기를 test에 적용 → Kaggle 파일 (CPU 몇 분, 일대일 보정 포함).

  새 점수 = 순위표 점수(0~1) + WEIGHT × (리뷰를 붙인 BM25 점수 − 설명만 BM25 점수) − 세기 × log(인기)
train 20,000건의 리뷰를 각자의 정답 상품 문서에 붙인다. test 리뷰는 질의로만 쓴다.
실행: python -m scripts.review [--base hybrid rerank] [--model trainpart full] [--debug]
먼저 필요한 파일: scripts.demand와 같다 (bm25plus·하이브리드·재순위화의 test 파일과 기록, demand_<순위표>.json)
결과:
  outputs/runs/bm25plus_reviews_test.npz                리뷰를 붙인 BM25 순위표
  outputs/submissions/hybrid_review.csv                 하이브리드 + 예전 리뷰 + 일대일 보정
  outputs/submissions/rerank_<방식>[_full]_review.csv   재순위화 + 예전 리뷰 + 일대일 보정
  outputs/metrics/review.json                           파일마다 세기, 일대일 보정만 한 상위 10과 겹치는 비율, train 상품 비율
"""
import argparse

import numpy as np

from scripts.demand import MODELS, kept_share, make_plan
from scripts.demand_tune import BASES, DEMAND_BM25, load_base, load_demand
from scripts.dense_train import load_splits, save_json
from scripts.hybrid import train_item_share, write_kaggle
from scripts.hybrid_files import run_path, tag
from scripts.make_runs import BM25_VARIANTS, DEPTH as RUN_DEPTH, fit_bm25
from src.demand import DEPTH, apply_demand
from src.evaluate import gold_rows
from src.fusion import Run
from src.retrieval import load_run, save_run
from src.review_doc import WEIGHT, review_gain
from src.text import query_text
from src.utils import OUTPUT_DIR, SEED, TOP_K, require, set_seed

REVIEW_RUN = f"{DEMAND_BM25}_reviews"   # 순위표 파일 이름: bm25plus_reviews


def write_review_run(catalog: list[dict], train: list[dict], test: list[dict], depth: int, debug: bool) -> Run:
    """train 리뷰를 모두 붙인 상품 문서로 test를 검색한 순위표 (파일로도 저장). 설정과 리뷰 IDF는 bm25plus test 순위표와 같다."""
    reviews = [query_text(q) for q in train]
    rows = gold_rows(train, [item["item_id"] for item in catalog])
    index = fit_bm25(BM25_VARIANTS[DEMAND_BM25], catalog, (rows, reviews)).fit_query_idf(reviews)
    run = index.search([query_text(q) for q in test], depth)
    save_run(run_path(tag(REVIEW_RUN, debug), "test"), *run, [q["query_id"] for q in test])
    return run


def main() -> None:
    p = argparse.ArgumentParser(description="예전 리뷰 붙이기 test 적용 + Kaggle 파일")
    p.add_argument("--base", nargs="+", choices=BASES, default=list(BASES), help="점수를 더할 순위표")
    p.add_argument("--model", nargs="+", choices=MODELS, default=list(MODELS), help="(rerank) test 점수를 매긴 모델")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)

    # 1) 몇 분 걸리는 검색 전에 모든 준비를 확인하고, 예전 파일이 새 결과처럼 남지 않게 지운다
    plan = make_plan(args.base, args.model, args.debug, suffix="review")
    catalog, trainpart, dev, test = load_splits(args.debug)
    id_list, n_items = [item["item_id"] for item in catalog], len(catalog)
    plain = load_run(require(run_path(tag(DEMAND_BM25, args.debug), "test"),
                             "python -m scripts.make_runs --bm25-only" + (" --debug" if args.debug else "")),
                     [q["query_id"] for q in test])
    demand = load_demand("test", {"test": test}, n_items, args.debug)
    for _, _, name, _ in plan:
        (OUTPUT_DIR / "submissions" / f"{name}.csv").unlink(missing_ok=True)

    # 2) 리뷰를 붙인 검색은 한 번만 하고, 순위표마다 자기 후보의 오른 점수를 더한다
    train = trainpart + dev
    attached = write_review_run(catalog, train, test, min(RUN_DEPTH, n_items), args.debug)
    is_train = np.zeros(n_items, dtype=bool)
    is_train[gold_rows(train, id_list)] = True
    files = {}
    for base, model, name, choice in plan:
        (rows, scores), _ = load_base(base, "test", test, args.debug, model)
        rows, scores = rows[:, :DEPTH], scores[:, :DEPTH]
        gain = review_gain(plain, attached, rows, n_items)
        without, _ = apply_demand(rows, scores, demand, choice["strength"])
        ranked, _ = apply_demand(rows, scores, demand, choice["strength"], bonus=WEIGHT * gain)
        path = write_kaggle(name, ranked, test, id_list)
        f = files[name] = {"file": str(path), "base": base, "model": model, "weight": WEIGHT, "strength": choice["strength"],
                           "source": choice["source"], "kept_top10": kept_share(without[:, :TOP_K], ranked[:, :TOP_K]),
                           **train_item_share(ranked, is_train)}
        print(f"  {path.name:36s} 리뷰 세기 {WEIGHT}, 일대일 세기 {f['strength']} | 일대일 보정만 한 상위 10과 겹침 "
              f"{f['kept_top10']:.3f} | train 상품 비율: 상위10 {f['train_share_top10']:.3f}, 1등 {f['train_share_top1']:.3f}")
    save_json(OUTPUT_DIR / "metrics" / f"{tag('review', args.debug)}.json", files)


if __name__ == "__main__":
    main()
