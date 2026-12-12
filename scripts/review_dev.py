"""예전 리뷰 붙이기의 dev 모의 (CPU 몇 분). 세기를 고르지 않고, 이득이 있는지와 src.review_doc.WEIGHT가 좋은 구간인지 본다.

dev 정답은 trainpart 상품과 겹치지 않아 예전 리뷰가 없다 → 그대로는 효과를 잴 수 없어 리뷰 5개를 나눠 흉내 낸다:
  리뷰 3개 = 질의, 나머지 2개 = 예전 리뷰. 나누기를 N_SPLITS번 바꿔 평균한다.
  본 상품인 경우   : train 20,000건의 예전 리뷰를 모두 붙인 색인
  안 본 상품인 경우: trainpart 18,000건만 붙인 색인 (dev 정답에는 리뷰가 없음)
  점수 = 0.49 × 본 상품 R@10 + 0.51 × 안 본 상품 R@10   (test 정답의 약 49%가 train 상품)
순위표 점수와 인기는 리뷰 5개로 만든 기존 파일 그대로다. 실제 test는 리뷰 5:5라 이 모의는 효과를 작게 잰다.
검산 (틀리면 결과를 쓰지 않고 멈춤): ① 리뷰 5개로 만든 "설명만" = 저장된 bm25plus dev 순위표
                                     ② 일대일 보정까지의 R@10 = demand_<순위표>.json의 기록  ③ 세기 0 = 일대일 보정만 한 결과
실행: python -m scripts.review_dev [--base hybrid rerank] [--debug]
먼저 필요한 파일: bm25plus dev·trainpart 순위표, 하이브리드 dev 후보, (rerank) dev 점수, demand_<순위표>.json
결과: outputs/metrics/review_dev.csv (세기별 표), outputs/metrics/review_dev.json
"""
import argparse
import csv

import numpy as np

from scripts.demand import read_strength
from scripts.demand_tune import BASES, DEMAND_BM25, load_base, load_demand
from scripts.dense_train import load_splits, save_json
from scripts.hybrid_files import run_path, tag
from scripts.make_runs import BM25_VARIANTS, DEPTH as RUN_DEPTH, fit_bm25
from src.bm25 import BM25
from src.demand import DEPTH, apply_demand
from src.evaluate import gold_rows
from src.fusion import Run
from src.retrieval import load_run
from src.review_doc import WEIGHT, review_gain
from src.text import SEP, query_text, review_texts
from src.utils import OUTPUT_DIR, SEED, TOP_K, set_seed

SEEN_SHARE = 0.49                                       # test 정답 중 train 상품 비율 (Kaggle 제출로 추정한 값)
N_QUERY = 3                                             # 질의로 쓰는 리뷰 수. 나머지가 예전 리뷰
N_SPLITS = 5
WEIGHTS = tuple(round(0.2 * i, 1) for i in range(9))    # 0, 0.2, ..., 1.6
assert WEIGHT in WEIGHTS, "실제로 쓰는 세기의 줄이 표에 있어야 한다"


def split_reviews(queries: list[dict], seed: int) -> tuple[list[str], list[str]]:
    """질의마다 리뷰를 무작위로 나눈다 → (질의로 쓸 문자열들, 예전 리뷰로 쓸 문자열들). 두 쪽은 겹치지 않는다."""
    rng = np.random.default_rng(seed)
    asked, known = [], []
    for q in queries:
        reviews = review_texts(q)
        if len(reviews) <= N_QUERY:
            raise ValueError(f"{q['query_id']}: 리뷰가 {len(reviews)}개 → {N_QUERY}개를 질의로 쓰면 붙일 리뷰가 없음")
        order = rng.permutation(len(reviews))
        asked.append(SEP.join(reviews[i] for i in order[:N_QUERY]))
        known.append(SEP.join(reviews[i] for i in order[N_QUERY:]))
    return asked, known


def simulate(variant: dict, catalog: list[dict], trainpart: list[dict], dev: list[dict], plain_index: BM25,
             seed: int, depth: int) -> tuple[Run, Run, Run]:
    """나누기 한 번 → dev 순위표 (설명만, 본 상품인 경우, 안 본 상품인 경우). 셋 다 질의는 리뷰 3개.

    plain_index: 설명만으로 색인한 BM25 (나누기마다 같으므로 밖에서 한 번만 만든다).
    """
    item_id_list = [item["item_id"] for item in catalog]
    asked, known_dev = split_reviews(dev, seed)
    _, known_train = split_reviews(trainpart, seed)
    train_rows, dev_rows = gold_rows(trainpart, item_id_list), gold_rows(dev, item_id_list)
    idf_from = [query_text(q) for q in trainpart]        # 질의 단어 가중치는 bm25plus dev 순위표와 같은 재료
    worlds = [(np.concatenate([train_rows, dev_rows]), known_train + known_dev), (train_rows, known_train)]
    runs = [plain_index.fit_query_idf(idf_from).search(asked, depth)]
    for reviews in worlds:
        runs.append(fit_bm25(variant, catalog, reviews).fit_query_idf(idf_from).search(asked, depth))
    return tuple(runs)


def mix(seen: np.ndarray, unseen: np.ndarray) -> np.ndarray:
    """본 상품인 경우와 안 본 상품인 경우의 결과를 test의 비율로 섞는다."""
    return SEEN_SHARE * seen + (1 - SEEN_SHARE) * unseen


def check_problems(base: str, before: float, recorded: float, same_plain: bool) -> list[str]:
    """검산. 빈 목록 = 통과."""
    problems = []
    if not same_plain:
        problems.append(f"① 리뷰 5개로 만든 설명만 순위표가 저장된 {DEMAND_BM25} dev 순위표와 다름 → BM25 설정이 어긋남")
    if before != recorded:
        problems.append(f"② {base}: 일대일 보정까지의 R@10 {before:.4f} ≠ demand_{base}.json의 기록 {recorded:.4f}")
    return problems


def main() -> None:
    p = argparse.ArgumentParser(description="예전 리뷰 붙이기 dev 모의")
    p.add_argument("--base", nargs="+", choices=BASES, default=list(BASES), help="점수를 더할 순위표")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    table_path, json_path = (OUTPUT_DIR / "metrics" / f"{tag('review_dev', args.debug)}.{ext}" for ext in ("csv", "json"))
    for path in (table_path, json_path):   # 중간에 멈추면 예전 결과가 새 결과처럼 남지 않게
        path.unlink(missing_ok=True)
    catalog, trainpart, dev, _ = load_splits(args.debug)
    n_items, variant, depth = len(catalog), BM25_VARIANTS[DEMAND_BM25], min(RUN_DEPTH, len(catalog))
    gold = gold_rows(dev, [item["item_id"] for item in catalog])
    demand = load_demand("dev", {"dev": dev, "trainpart": trainpart}, n_items, args.debug)
    bases = {}
    for base in args.base:
        (rows, scores), source = load_base(base, "dev", dev, args.debug)
        bases[base] = (rows[:, :DEPTH], scores[:, :DEPTH], read_strength(base, source, args.debug))

    plain_index = fit_bm25(variant, catalog)
    saved_rows, _ = load_run(run_path(tag(DEMAND_BM25, args.debug), "dev"), [q["query_id"] for q in dev])
    full_rows, _ = plain_index.fit_query_idf([query_text(q) for q in trainpart]).search([query_text(q) for q in dev], depth)
    same_plain = np.array_equal(full_rows, saved_rows)

    # hits[순위표][세기 번호] = [본 상품, 안 본 상품] 각각 질의별로 맞힌 비율 (나누기 평균)
    hits = {base: np.zeros((len(WEIGHTS), 2, len(dev))) for base in bases}
    for i in range(N_SPLITS):
        plain, *worlds = simulate(variant, catalog, trainpart, dev, plain_index, SEED + i, depth)
        for base, (rows, scores, choice) in bases.items():
            for w, attached in enumerate(worlds):
                gain = review_gain(plain, attached, rows, n_items)
                for j, weight in enumerate(WEIGHTS):
                    ranked, _ = apply_demand(rows, scores, demand, choice["strength"], bonus=weight * gain)
                    hits[base][j, w] += (ranked[:, :TOP_K] == gold[:, None]).any(axis=1) / N_SPLITS
        print(f"나누기 {i + 1}/{N_SPLITS} 끝", flush=True)

    table, summary = [], {}
    for base, (_, _, choice) in bases.items():
        mixed = np.array([mix(*h) for h in hits[base]])
        ranked, _ = apply_demand(*bases[base][:2], demand, choice["strength"])
        before = float((ranked[:, :TOP_K] == gold[:, None]).any(axis=1).mean())
        problems = check_problems(base, before, choice["recall@10"], same_plain)
        if not np.allclose(mixed[0], (ranked[:, :TOP_K] == gold[:, None]).any(axis=1)):
            problems.append(f"③ {base}: 오른 점수 × 0을 더한 결과가 일대일 보정만 한 결과와 다름")
        if problems:
            raise SystemExit("\n".join(["검산 실패 → 결과를 쓰지 않고 멈춤", *problems]))
        print(f"\n[{base}] 검산 통과, 일대일 보정(세기 {choice['strength']})까지 R@10 {before:.4f}")
        for j, weight in enumerate(WEIGHTS):
            diff = mixed[j] - mixed[0]
            seen, unseen = hits[base][j].mean(axis=1) - hits[base][0].mean(axis=1)
            row = {"base": base, "weight": weight, "recall@10": float(mixed[j].mean()), "gain": float(diff.mean()),
                   "gain_se": float(diff.std() / np.sqrt(len(dev))), "gain_seen": float(seen), "gain_unseen": float(unseen)}
            table.append(row)
            mark = " ← WEIGHT" if weight == WEIGHT else ""
            print(f"  세기 {weight:.1f}  R@10 {row['recall@10']:.4f} ({row['gain']:+.4f} ± {row['gain_se']:.4f})  "
                  f"본 상품 {seen:+.4f}, 안 본 상품 {unseen:+.4f}{mark}")
            if weight == WEIGHT:
                summary[base] = {**row, "strength": choice["strength"], "recall@10_before": before}

    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    save_json(json_path, {"weight": WEIGHT, "seen_share": SEEN_SHARE, "n_query_reviews": N_QUERY, "n_splits": N_SPLITS,
                          "bm25": DEMAND_BM25, "bases": summary})
    print(f"\n저장: {table_path}, {json_path}")


if __name__ == "__main__":
    main()
