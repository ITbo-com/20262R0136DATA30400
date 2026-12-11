"""재순위화 후보 개수 K 정하기 (CPU): dev Recall@K 곡선.

재순위화 모델은 후보 K개 안에서만 순서를 바꾼다 → 최종 R@10의 천장 = 후보의 R@K.
K를 키우면 천장이 오르지만 cross-encoder 비용도 K에 비례한다 (test 19,858건 × K쌍).

  ① 단독 검색기 + 지금 후보 설정(scripts/hybrid.py의 CANDIDATE_PARAMS)의 R@K 곡선, K를 늘릴 때 새로 들어오는 질의 수
  ② K마다 297개 합치기 설정 중 R@K 최고 → K에 따라 후보 설정을 바꿔야 하는지
  ③ K마다 test cross-encoder 쌍 수
주의: 순위표 깊이가 1000이라 K = 1000은 끝자리 값이다. CC는 각 순위표의 꼴찌(1000등)를 0점으로 만들므로
      CC 설정의 R@1000은 아주 약간 낮게 나올 수 있다 (정답이 정확히 1000등인 질의만 해당).

실행: python -m scripts.recall_curve [--dense <run>] [--debug]   (CPU 약 10분)
필요: outputs/runs/<bm25|bm25_title3|bm25plus|Dense>_dev.npz (scripts.make_runs. Dense dev 순위표는 SageMaker에서 내려받아도 된다)
결과: outputs/metrics/recall_curve.csv (합치기 설정마다 R@K 한 줄) + 화면
"""
import argparse
import csv
import time

import numpy as np

from scripts.dense_train import load_splits
from scripts.hybrid import CANDIDATE_PARAMS
from scripts.hybrid_files import DENSE_RUN, run_path, tag
from scripts.hybrid_tune import BM25_NAMES, fuse_with, grid, params_of, pick
from src.evaluate import gold_rows, recall_at_k_rows
from src.retrieval import load_run
from src.utils import OUTPUT_DIR, SEED, require, set_seed

KS = (10, 20, 50, 100, 200, 300, 500, 1000)
TEST_QUERIES = 19_858   # test 질의 수 (cross-encoder 비용 계산용)


def usable_ks(ks: tuple[int, ...], depth: int) -> list[int]:
    """순위표 깊이 안의 K만 (--debug의 작은 catalog에서는 순위표가 1000보다 얕다)."""
    return [k for k in ks if k <= depth]


def recall_curve(rows: np.ndarray, gold: np.ndarray, ks) -> dict[str, float]:
    """순위표 하나의 R@K들. rows = 질의마다 1등부터의 catalog 행 번호."""
    return {f"recall@{k}": recall_at_k_rows(rows, gold, k) for k in ks}


def score_curve(params: dict, runs: dict, dense: str, gold: np.ndarray, n_items: int, ks) -> dict:
    """합치기 설정 하나 → 표 한 줄 (설정 + R@K들). 가장 큰 K까지만 합친다."""
    rows, _ = fuse_with(params, runs, dense, max(ks), n_items)
    return {**params, **recall_curve(rows, gold, ks)}


def describe(params: dict) -> str:
    """설정 → 짧은 이름. 예: bm25plus cc α=0.6, bm25plus rrf k=10 α=0.5"""
    k = "" if params["k"] is None else f" k={params['k']}"
    return f"{params['bm25']} {params['method']}{k} α={params['alpha']}"


def main() -> None:
    p = argparse.ArgumentParser(description="dev Recall@K 곡선 (재순위화 후보 개수 정하기)")
    p.add_argument("--dense", default=DENSE_RUN)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    start = time.time()
    catalog, _, dev, _ = load_splits(args.debug)
    n_items, n_dev = len(catalog), len(dev)
    gold = gold_rows(dev, [item["item_id"] for item in catalog])
    dev_ids = [q["query_id"] for q in dev]
    hint = ("python -m scripts.make_runs" + (f" --dense {args.dense}" if args.dense != DENSE_RUN else "")
            + (" --debug" if args.debug else "") + "  (Dense dev 순위표는 SageMaker의 outputs/runs/에서 내려받아도 됨)")
    runs = {name: load_run(require(run_path(tag(name, args.debug), "dev"), hint), dev_ids)
            for name in (*BM25_NAMES, args.dense)}
    ks = usable_ks(KS, min(rows.shape[1] for rows, _ in runs.values()))
    head = "".join(f"{'R@' + str(k):>8s}" for k in ks)

    print(f"① R@K 곡선 (dev {n_dev:,}건)")
    print(f"  {'':28s}{head}")
    for name, (rows, _) in runs.items():
        curve = recall_curve(rows, gold, ks)
        print(f"  {name:28s}" + "".join(f"{curve[f'recall@{k}']:8.4f}" for k in ks))
    chosen = score_curve(CANDIDATE_PARAMS, runs, args.dense, gold, n_items, ks)
    print(f"  {'후보: ' + describe(CANDIDATE_PARAMS):28s}" + "".join(f"{chosen[f'recall@{k}']:8.4f}" for k in ks))
    print("  후보 설정에서 K를 늘리면 정답이 새로 후보에 들어오는 질의 수:")
    for small, big in zip(ks, ks[1:]):
        gain = chosen[f"recall@{big}"] - chosen[f"recall@{small}"]
        print(f"    K {small:>4d} → {big:>4d}: R@K {gain:+.4f} (질의 {round(gain * n_dev):>3d}건)")

    table = []
    for bm25 in BM25_NAMES:
        table += [{"dense": args.dense, **score_curve(s, runs, args.dense, gold, n_items, ks)}
                  for s in grid() if s["bm25"] == bm25]
        print(f"  {bm25}: 설정 {len(table)}개까지 완료 ({(time.time() - start) / 60:.1f}분)")
    path = OUTPUT_DIR / "metrics" / f"{tag('recall_curve', args.debug)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"표 저장: {path} ({len(table)}줄, {(time.time() - start) / 60:.1f}분)")

    print(f"② K마다 {len(table)}개 설정 중 R@K 최고 (동점이면 R@10 높은 설정)")
    for k in ks:
        best = pick(table, f"recall@{k}", "recall@10")
        mark = "← 지금 후보 설정" if params_of(best) == CANDIDATE_PARAMS else \
            f"(지금 후보 설정 {chosen[f'recall@{k}']:.4f}, 차이 {best[f'recall@{k}'] - chosen[f'recall@{k}']:+.4f})"
        print(f"  K={k:>4d}: {describe(best):28s} R@K {best[f'recall@{k}']:.4f}  {mark}")

    print(f"③ test cross-encoder 쌍 수 (질의 {TEST_QUERIES:,}건 × K)")
    print("  " + ", ".join(f"K={k}: {TEST_QUERIES * k / 1e6:.1f}백만" for k in ks if k >= 50))


if __name__ == "__main__":
    main()
