"""예전 리뷰 붙이기를 test에 적용 → Kaggle 파일 (CPU 몇 분, 일대일 보정 포함).

  새 점수 = 순위표 점수(0~1) + WEIGHT × (리뷰를 붙인 BM25 점수 − 설명만 BM25 점수) − 세기 × log(인기)
train 20,000건의 리뷰를 각자의 정답 상품 문서에 붙인다. test 리뷰는 질의로만 쓴다.
  --votes : 예전 리뷰끼리만 비교한 점수도 더한다 (세기는 src.review_doc.VOTES_WEIGHTS)
  --time  : 시각 점수도 더하고 인기를 셀 때도 쓴다 (src.time_signal). --votes와 함께만 쓴다
  --meta  : 더하는 시각 점수를 시각 + 리뷰 정보(도움돼요 수, 구매 인증, 별점, 글 길이) 점수로 바꾼다 (src.meta_signal).
            --time과 함께만 쓴다. 인기를 셀 때는 그대로 시각만 쓴다
  --unique: 마지막에 "상품 하나의 주인은 질의 하나" 조건으로 한 번 더 줄 세운다 (src.one_to_one). 최종 구조라서
            --votes --time --meta --base rerank와 함께만 쓴다
실행: python -m scripts.review [--votes [--time [--meta [--unique]]]] [--base hybrid rerank] [--model trainpart full] [--debug]
먼저 필요한 파일: scripts.demand와 같다 (bm25plus·하이브리드·재순위화의 test 파일과 기록, demand_<순위표>.json).
                    --time은 time_signal.json도 (scripts.time_tune 또는 configs/에서 복사)
                    --meta는 meta_signal.json도 (scripts.meta_tune 또는 configs/에서 복사)
                    --unique는 match_prob.json도 (configs/에서 복사)
결과:
  outputs/runs/bm25plus_reviews_test.npz                리뷰를 붙인 BM25 순위표
  outputs/submissions/hybrid_review.csv                 하이브리드 + 예전 리뷰 + 일대일 보정
  outputs/submissions/rerank_<방식>[_full]_review.csv   재순위화 + 예전 리뷰 + 일대일 보정
  outputs/metrics/review.json                           파일마다 세기, 일대일 보정만 한 상위 10과 겹치는 비율, train 상품 비율
  --votes면 outputs/runs/reviews_only_test.npz(예전 리뷰만 검색한 순위표)도 만들고, 파일 이름 끝이 _votes, 기록은 votes.json
  --votes --time이면 파일 이름 끝이 _time, 기록은 time.json
  --meta까지 주면 파일 이름 끝이 _meta, 기록은 meta.json
  --unique까지 주면 파일 이름 끝이 _unique, 기록은 unique.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.demand import MODELS, kept_share, make_plan
from scripts.demand_tune import BASES, DEMAND_BM25, load_base, load_demand
from scripts.dense_train import load_splits, save_json
from scripts.hybrid import train_item_share, write_kaggle
from scripts.hybrid_files import run_path, tag
from scripts.make_runs import BM25_VARIANTS, DEPTH as RUN_DEPTH, fit_bm25
from scripts.meta_tune import load_meta_signal
from scripts.time_tune import load_signal
from src.bm25 import BM25
from src.demand import DEPTH, apply_demand, item_demand
from src.evaluate import gold_rows
from src.fusion import Run
from src.meta_signal import SEEN_WEIGHT as META_SEEN_WEIGHT, UNSEEN_WEIGHT as META_UNSEEN_WEIGHT, review_meta
from src.one_to_one import settle
from src.retrieval import load_run, save_run
from src.review_doc import VOTE_BM25, VOTE_DEPTH, VOTES_WEIGHTS, WEIGHT, review_gain, review_votes
from src.text import query_text
from src.time_signal import DEMAND_WEIGHT as DEMAND_TIME_WEIGHT, SEEN_WEIGHT, WEIGHT as GUESSED_WEIGHT, review_times
from src.utils import OUTPUT_DIR, SEED, TOP_K, require, set_seed

REVIEW_RUN = f"{DEMAND_BM25}_reviews"   # 순위표 파일 이름: bm25plus_reviews
VOTE_RUN = "reviews_only"


def match_path(debug: bool) -> Path:
    """최종 점수를 확률로 바꾸는 계수. 예: outputs/metrics/match_prob.json"""
    return OUTPUT_DIR / "metrics" / f"{tag('match_prob', debug)}.json"


def read_match(source: dict, debug: bool) -> dict:
    """계수 기록. 맞춘 뒤에 재순위화 설정(방식, K, α)이 바뀌었으면 점수의 뜻이 달라진 것 → 멈춘다."""
    path = require(match_path(debug), "configs/match_prob.json을 이 이름으로 복사")
    match = json.loads(path.read_text(encoding="utf-8"))
    if match["source"] != source:
        raise SystemExit(f"{path}: 계수를 맞출 때의 재순위화 설정 {match['source']} ≠ 지금 {source}")
    return match


def write_review_run(catalog: list[dict], train: list[dict], test: list[dict], depth: int, debug: bool) -> Run:
    """train 리뷰를 모두 붙인 상품 문서로 test를 검색한 순위표 (파일로도 저장). 설정과 리뷰 IDF는 bm25plus test 순위표와 같다."""
    reviews = [query_text(q) for q in train]
    rows = gold_rows(train, [item["item_id"] for item in catalog])
    index = fit_bm25(BM25_VARIANTS[DEMAND_BM25], catalog, (rows, reviews)).fit_query_idf(reviews)
    run = index.search([query_text(q) for q in test], depth)
    save_run(run_path(tag(REVIEW_RUN, debug), "test"), *run, [q["query_id"] for q in test])
    return run


def write_vote_run(catalog: list[dict], train: list[dict], test: list[dict], debug: bool) -> Run:
    """train 리뷰 묶음만 색인해 (상품 설명 없이) test를 검색한 순위표. 행 번호 = 그 리뷰의 정답 상품 (파일로도 저장)."""
    reviews = [query_text(q) for q in train]
    item_rows = gold_rows(train, [item["item_id"] for item in catalog])
    index = BM25(**VOTE_BM25).fit(reviews).fit_query_idf(reviews)
    bundles, scores = index.search([query_text(q) for q in test], min(VOTE_DEPTH, len(reviews)))
    run = item_rows[bundles], scores
    save_run(run_path(tag(VOTE_RUN, debug), "test"), *run, [q["query_id"] for q in test])
    return run


def main() -> None:
    p = argparse.ArgumentParser(description="예전 리뷰 붙이기 test 적용 + Kaggle 파일")
    p.add_argument("--votes", action="store_true", help="예전 리뷰끼리만 비교한 점수도 더함 (파일 이름 끝 _votes)")
    p.add_argument("--time", action="store_true", help="시각 점수도 더함 (파일 이름 끝 _time, --votes와 함께)")
    p.add_argument("--meta", action="store_true", help="시각 점수를 시각 + 리뷰 정보 점수로 바꿈 (파일 이름 끝 _meta, --time과 함께)")
    p.add_argument("--unique", action="store_true", help="상품마다 주인 질의 하나 조건으로 다시 줄 세움 (파일 이름 끝 _unique)")
    p.add_argument("--base", nargs="+", choices=BASES, default=list(BASES), help="점수를 더할 순위표")
    p.add_argument("--model", nargs="+", choices=MODELS, default=list(MODELS), help="(rerank) test 점수를 매긴 모델")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    if args.time and not args.votes:
        p.error("--time은 --votes와 함께 쓴다")
    if args.meta and not args.time:
        p.error("--meta는 --votes --time과 함께 쓴다")
    if args.unique and not (args.meta and args.base == ["rerank"]):
        p.error("--unique는 --votes --time --meta --base rerank와 함께 쓴다")
    set_seed(SEED)

    # 1) 몇 분 걸리는 검색 전에 모든 준비를 확인하고, 예전 파일이 새 결과처럼 남지 않게 지운다
    suffix = next((name for name in ("unique", "meta", "time", "votes") if getattr(args, name)), "review")
    gain_weight, vote_weight = VOTES_WEIGHTS if args.votes else (WEIGHT, 0.0)
    plan = make_plan(args.base, args.model, args.debug, suffix=suffix)
    match = read_match(plan[0][3]["source"], args.debug) if args.unique else None
    catalog, trainpart, dev, test = load_splits(args.debug)
    id_list, n_items = [item["item_id"] for item in catalog], len(catalog)
    plain = load_run(require(run_path(tag(DEMAND_BM25, args.debug), "test"),
                             "python -m scripts.make_runs --bm25-only" + (" --debug" if args.debug else "")),
                     [q["query_id"] for q in test])
    demand = plain_demand = load_demand("test", {"test": test}, n_items, args.debug)
    train = trainpart + dev
    meta = load_meta_signal(catalog, train, args.debug) if args.meta else None
    signal = meta.time if meta is not None else load_signal(catalog, train, args.debug) if args.time else None
    if signal is not None:   # 같은 bm25plus 순위표로 세되, 시기가 안 맞는 본 상품에는 표를 덜 준다
        test_times = review_times(test)
        demand = item_demand([plain], n_items, extra=[DEMAND_TIME_WEIGHT * signal.overlap_scores(test_times, plain[0][:, :DEPTH])])
        time_weights = (META_SEEN_WEIGHT, META_UNSEEN_WEIGHT) if meta is not None else (SEEN_WEIGHT, GUESSED_WEIGHT)
    for _, _, name, _ in plan:
        (OUTPUT_DIR / "submissions" / f"{name}.csv").unlink(missing_ok=True)

    # 2) 리뷰를 붙인 검색은 한 번만 하고, 순위표마다 자기 후보의 오른 점수를 더한다
    attached = write_review_run(catalog, train, test, min(RUN_DEPTH, n_items), args.debug)
    vote_run = write_vote_run(catalog, train, test, args.debug) if args.votes else None
    is_train = np.zeros(n_items, dtype=bool)
    is_train[gold_rows(train, id_list)] = True
    files = {}
    for base, model, name, choice in plan:
        (rows, scores), _ = load_base(base, "test", test, args.debug, model)
        bonus = gain_weight * review_gain(plain, attached, rows, n_items)
        if vote_run is not None:
            bonus = bonus + vote_weight * review_votes(vote_run, rows, n_items)
        if meta is not None:
            bonus = bonus + meta.bonus(test_times, review_meta(test), rows)
        elif signal is not None:
            bonus = bonus + signal.bonus(test_times, rows)
        without, _ = apply_demand(rows, scores, plain_demand, choice["strength"])
        ranked, final = apply_demand(rows, scores, demand, choice["strength"], bonus=bonus)
        if match is not None:
            ranked, _ = settle(ranked, final, np.array(match["weights"]), match["missing"], n_items)
        path = write_kaggle(name, ranked, test, id_list)
        f = files[name] = {"file": str(path), "base": base, "model": model, "weight": gain_weight, "vote_weight": vote_weight,
                           **({"time_weight_seen": time_weights[0], "time_weight_unseen": time_weights[1],
                               "demand_time_weight": DEMAND_TIME_WEIGHT} if signal else {}),
                           **({"match_weights": match["weights"], "missing": match["missing"]} if match else {}),
                           "strength": choice["strength"], "source": choice["source"], "kept_top10": kept_share(without[:, :TOP_K], ranked[:, :TOP_K]),
                           **train_item_share(ranked, is_train)}
        print(f"  {path.name:36s} 리뷰 세기 {gain_weight} + {vote_weight}, 일대일 세기 {f['strength']} | 일대일 보정만 한 상위 10과 겹침 "
              f"{f['kept_top10']:.3f} | train 상품 비율: 상위10 {f['train_share_top10']:.3f}, 1등 {f['train_share_top1']:.3f}")
    save_json(OUTPUT_DIR / "metrics" / f"{tag(suffix, args.debug)}.json", files)


if __name__ == "__main__":
    main()
