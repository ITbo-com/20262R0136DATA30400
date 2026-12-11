"""강화 BM25의 k1, b 다시 고르기 (스펙 3-5): 제목×3으로 문서 길이 분포가 바뀌었으므로.

BM25 종류 2개(bm25_title3, bm25plus) × 예전 격자 24조합의 dev R@10, R@100.
R@10 최고가 지금 값 (3.0, 1.0)보다 0.005 이상 좋을 때만 바꾼다.

실행: python -m scripts.bm25plus_tune [--debug]   (CPU 약 15분: 조합당 약 18초 × 48)
결과: outputs/metrics/bm25plus_tune.csv, 마지막 두 줄(BM25 종류마다 하나)의 값을 scripts/make_runs.py의 BM25_VARIANTS에 옮겨 적는다.
"""
import argparse
import csv
import time

from scripts.bm25 import dev_metrics
from scripts.bm25_tune import B_GRID, K1_GRID
from scripts.dense_summary import clears_min_gain
from scripts.dense_train import load_splits
from scripts.hybrid_files import tag
from scripts.make_runs import BM25_VARIANTS, fit_bm25, idf_reviews
from src.text import query_text
from src.utils import OUTPUT_DIR, SEED, set_seed

TUNED = ("bm25_title3", "bm25plus")
CURRENT = (3.0, 1.0)   # 기본 BM25에서 고른 (k1, b)


def pick_k1_b(results: list[dict]) -> tuple[float, float]:
    """R@10 최고 (k1, b). 단, 지금 값 CURRENT보다 MIN_GAIN 이상 좋을 때만 바꾼다 (동점이면 먼저 나온 조합)."""
    best = max(results, key=lambda r: r["recall@10"])
    now = next((r for r in results if (r["k1"], r["b"]) == CURRENT), None)
    if now is None:
        raise ValueError(f"지금 값 {CURRENT}이 결과에 없음 (K1_GRID·B_GRID 확인)")
    return (best["k1"], best["b"]) if clears_min_gain(best["recall@10"] - now["recall@10"]) else CURRENT


def main() -> None:
    p = argparse.ArgumentParser(description="강화 BM25의 k1, b 다시 고르기")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    catalog, trainpart, dev, _ = load_splits(args.debug)
    item_id_list = [item["item_id"] for item in catalog]
    review_docs = [query_text(q) for q in idf_reviews("dev", trainpart, dev)]   # dev 채점용 리뷰 IDF
    rows, chosen = [], {}
    for name in TUNED:
        results = []
        for k1 in K1_GRID:
            for b in B_GRID:
                start = time.time()
                variant = {**BM25_VARIANTS[name], "k1": k1, "b": b}
                bm25 = fit_bm25(variant, catalog)
                if variant["review_idf"]:
                    bm25.fit_query_idf(review_docs)
                metrics = dev_metrics(bm25, dev, item_id_list)
                row = {"variant": name, "k1": k1, "b": b, **metrics, "seconds": round(time.time() - start, 1)}
                results.append(row)
                rows.append(row)
                print(f"[{name}] k1={k1}, b={b} → R@10 {metrics['recall@10']:.4f}, "
                      f"R@100 {metrics['recall@100']:.4f} ({row['seconds']:.0f}초)")
        best = max(r["recall@10"] for r in results)
        now = next(r["recall@10"] for r in results if (r["k1"], r["b"]) == CURRENT)
        chosen[name] = (*pick_k1_b(results), best, now)

    path = OUTPUT_DIR / "metrics" / f"{tag('bm25plus_tune', args.debug)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"표 저장: {path} ({len(rows)}행)")
    for name, (k1, b, best, now) in chosen.items():
        print(f"최종 선택 {name}: k1={k1}, b={b}  (R@10 최고 {best:.4f} vs 지금 {CURRENT} {now:.4f}) "
              f"→ scripts/make_runs.py BM25_VARIANTS[{name!r}]에 옮겨 적기")


if __name__ == "__main__":
    main()
