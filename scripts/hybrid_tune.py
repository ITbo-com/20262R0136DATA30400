"""하이브리드 dev 튜닝 (CPU, 스펙 7-1): BM25 종류 3 × (RRF 88 + CC 11) = 297개 설정의 dev R@10, R@100.

실행: python -m scripts.hybrid_tune [--dense <run>] [--debug]   (약 6~10분)
결과: outputs/metrics/hybrid_tune.csv + 화면
  ① 단독 기준선  ② BM25 종류 × 방법별 최고  ③ 리뷰 IDF 판단  ④ 최종 선택
③, ④를 scripts/hybrid.py의 STRONG_BM25, CANDIDATE_PARAMS, SUBMIT_PARAMS에 옮겨 적는다.
"""
import argparse
import csv
import time

from scripts.dense_summary import clears_min_gain
from scripts.dense_train import load_splits
from scripts.hybrid_files import DENSE_RUN, run_path, tag
from src.evaluate import gold_rows, recall_at_k_rows
from src.fusion import METHODS, fuse_pair
from src.retrieval import load_run
from src.utils import OUTPUT_DIR, SEED, require, set_seed

BM25_NAMES = ("bm25", "bm25_title3", "bm25plus")
RRF_KS = (1, 5, 10, 20, 30, 60, 100, 200)
ALPHAS = tuple(i / 10 for i in range(11))   # Dense 비중 0, 0.1, ..., 1 (양 끝 = 단독 검색기)
EVAL_TOP = 100                              # R@100까지 재므로 상위 100개만 만든다
PARAM_KEYS = ("bm25", "method", "k", "alpha")


def grid() -> list[dict]:
    """튜닝할 설정들 (표 순서): BM25 종류마다 RRF k × α 88개 → CC α 11개. CC는 k를 쓰지 않음 (None)."""
    settings = []
    for bm25 in BM25_NAMES:
        settings += [{"bm25": bm25, "method": "rrf", "k": k, "alpha": a} for k in RRF_KS for a in ALPHAS]
        settings += [{"bm25": bm25, "method": "cc", "k": None, "alpha": a} for a in ALPHAS]
    return settings


def fuse_with(params: dict, runs: dict, dense: str, top: int, n_items: int):
    """설정 하나 → 합친 순위표 (rows, scores). runs = {검색기 이름: 순위표}."""
    return fuse_pair(runs[params["bm25"]], runs[dense], params["method"], params["alpha"], params["k"],
                     top, n_items)


def score_setting(params: dict, runs: dict, dense: str, gold, n_items: int) -> dict:
    """설정 하나의 dev 점수 → 표 한 줄."""
    rows, _ = fuse_with(params, runs, dense, EVAL_TOP, n_items)
    return {**params, "recall@10": recall_at_k_rows(rows, gold, 10), "recall@100": recall_at_k_rows(rows, gold, 100)}


def pick(table: list[dict], metric: str, other: str) -> dict:
    """metric 최고 줄. 동점이면 other가 높은 줄, 그것도 같으면 표에서 먼저 나온 줄 (max는 처음 나온 최댓값을 돌려줌)."""
    return max(table, key=lambda r: (r[metric], r[other]))


def review_idf_gain(table: list[dict]) -> dict[str, float]:
    """리뷰 IDF의 몫 = bm25plus 줄들의 최고 − bm25_title3 줄들의 최고 (방법·k·α 무관), 지표별."""
    def best(name: str, metric: str) -> float:
        return max(r[metric] for r in table if r["bm25"] == name)
    return {m: best("bm25plus", m) - best("bm25_title3", m) for m in ("recall@10", "recall@100")}


def keep_review_idf(gain: dict[str, float]) -> bool:
    """R@10 또는 R@100이 MIN_GAIN(0.005) 이상 오를 때만 리뷰 IDF를 유지."""
    return any(clears_min_gain(g) for g in gain.values())


def final_choice(table: list[dict], keep_idf: bool) -> tuple[dict, dict]:
    """(후보용 = R@100 최고, Kaggle용 = R@10 최고). 리뷰 IDF를 버리면 bm25plus 줄은 뺀다."""
    pool = [r for r in table if keep_idf or r["bm25"] != "bm25plus"]
    return pick(pool, "recall@100", "recall@10"), pick(pool, "recall@10", "recall@100")


def endpoint_mismatches(table: list[dict], baselines: dict[str, tuple[float, float]], dense: str) -> list[dict]:
    """검산: α = 0 줄은 그 BM25 단독, α = 1 줄은 Dense 단독과 (R@10, R@100)이 같아야 한다. 다르면 합치기 버그."""
    wrong = []
    for r in table:
        if r["alpha"] in (0.0, 1.0):
            name = dense if r["alpha"] == 1.0 else r["bm25"]
            if (r["recall@10"], r["recall@100"]) != baselines[name]:
                wrong.append(r)
    return wrong


def params_of(row: dict) -> dict:
    return {key: row[key] for key in PARAM_KEYS}


def main() -> None:
    p = argparse.ArgumentParser(description="하이브리드 dev 튜닝")
    p.add_argument("--dense", default=DENSE_RUN)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    start = time.time()
    catalog, _, dev, _ = load_splits(args.debug)
    gold = gold_rows(dev, [item["item_id"] for item in catalog])
    dev_ids = [q["query_id"] for q in dev]
    hint = ("python -m scripts.make_runs" + (f" --dense {args.dense}" if args.dense != DENSE_RUN else "")
            + (" --debug" if args.debug else ""))
    runs = {name: load_run(require(run_path(tag(name, args.debug), "dev"), hint), dev_ids)
            for name in (*BM25_NAMES, args.dense)}

    print(f"① 단독 기준선 (dev {len(dev):,}건)")
    baselines = {}
    for name, (rows, _) in runs.items():
        baselines[name] = (recall_at_k_rows(rows, gold, 10), recall_at_k_rows(rows, gold, 100))
        print(f"  {name:20s} R@10 {baselines[name][0]:.4f}, R@100 {baselines[name][1]:.4f}")

    table = []   # 순서는 grid()와 같게 (BM25 종류별로 묶어 진행 상황을 보여 준다)
    for bm25 in BM25_NAMES:
        table += [{"dense": args.dense, **score_setting(s, runs, args.dense, gold, len(catalog))}
                  for s in grid() if s["bm25"] == bm25]
        print(f"  {bm25}: 설정 {len(table)}개까지 완료 ({(time.time() - start) / 60:.1f}분)")
    path = OUTPUT_DIR / "metrics" / f"{tag('hybrid_tune', args.debug)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"표 저장: {path} ({len(table)}줄, {(time.time() - start) / 60:.1f}분)")

    wrong = endpoint_mismatches(table, baselines, args.dense)
    print("검산 (α = 0, 1 줄 = 단독 기준선): " + ("통과" if not wrong else f"불일치 {len(wrong)}줄 → 합치기 코드 확인! 예: {wrong[0]}"))

    print("② BM25 종류 × 방법별 최고")
    for bm25 in BM25_NAMES:
        for method in METHODS:
            mine = [r for r in table if r["bm25"] == bm25 and r["method"] == method]
            for metric, other in (("recall@10", "recall@100"), ("recall@100", "recall@10")):
                r = pick(mine, metric, other)
                print(f"  {bm25:12s} {method:3s} {metric} 최고: k={r['k']}, α={r['alpha']} → "
                      f"R@10 {r['recall@10']:.4f}, R@100 {r['recall@100']:.4f}")

    gain = review_idf_gain(table)
    keep = keep_review_idf(gain)
    print(f"③ 리뷰 IDF (bm25plus 최고 − bm25_title3 최고): R@10 {gain['recall@10']:+.4f}, "
          f"R@100 {gain['recall@100']:+.4f} → {'유지' if keep else '제외'}")

    candidate, submit = final_choice(table, keep)
    print("④ 최종 선택 → scripts/hybrid.py에 옮겨 적기")
    strong = "bm25plus" if keep else "bm25_title3"
    print(f"  STRONG_BM25 = {strong!r}")
    if args.dense != DENSE_RUN:
        print(f"  (scripts/hybrid_files.py) DENSE_RUN = {args.dense!r}")
    print(f"  CANDIDATE_PARAMS = {params_of(candidate)}   "
          f"# dev R@100 {candidate['recall@100']:.4f}, R@10 {candidate['recall@10']:.4f}")
    print(f"  SUBMIT_PARAMS = {params_of(submit)}   "
          f"# dev R@10 {submit['recall@10']:.4f}, R@100 {submit['recall@100']:.4f}")
    for label, r in (("CANDIDATE_PARAMS", candidate), ("SUBMIT_PARAMS", submit)):
        if r["alpha"] in (0.0, 1.0):
            alone = args.dense if r["alpha"] == 1.0 else r["bm25"]
            print(f"  주의: {label}는 α = {r['alpha']} → {alone} 단독 (하이브리드 아님, 나머지 값은 의미 없음)")
        elif r["bm25"] != strong:
            print(f"  주의: {label}의 BM25({r['bm25']})가 STRONG_BM25({strong})와 다름")


if __name__ == "__main__":
    main()
