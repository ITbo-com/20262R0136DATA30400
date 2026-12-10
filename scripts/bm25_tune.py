"""BM25 dev 실험: 한 번에 한 가지씩 바꿔 가며 dev Recall을 비교한다 (스펙 5절).

실행: python -m scripts.bm25_tune   (약 10분)
결과: 콘솔 + outputs/metrics/bm25_tune.csv (보고서 ablation 행)
마지막 줄 "최종 선택"을 scripts/bm25.py의 PARAMS에 옮겨 적는다.
"""
import csv
import time

from scripts.bm25 import dev_metrics, load_dev_queries
from src.bm25 import BM25, QUERY_TF_MODES
from src.data import load_catalog
from src.text import item_text
from src.utils import OUTPUT_DIR, SEED, set_seed

BASELINE = {"k1": 1.2, "b": 0.75, "stem": True, "query_tf": "raw"}   # Lucene 기본값에서 출발
K1_GRID = (0.9, 1.2, 2.0, 3.0, 4.0, 6.0)
B_GRID = (0.5, 0.75, 0.9, 1.0)
MIN_GAIN = 0.005   # dev 2,000건에서 이보다 작은 차이는 우연일 수 있다 → 현재 설정 유지


def choose(results: list[dict], current: dict) -> dict:
    """이번 단계에서 Recall@10이 가장 높은 설정. 단, 현재 설정보다 MIN_GAIN 이상 좋아야 바꾼다."""
    best = max(results, key=lambda r: r["recall@10"])
    now = next(r for r in results if r["params"] == current)
    return best["params"] if best["recall@10"] - now["recall@10"] >= MIN_GAIN else current


def main() -> None:
    set_seed(SEED)
    catalog = load_catalog()
    item_ids = [item["item_id"] for item in catalog]
    docs = [item_text(item) for item in catalog]
    dev = load_dev_queries()
    done: dict[tuple, dict] = {}   # 같은 설정을 두 번 돌리지 않도록 결과를 기억
    rows: list[dict] = []          # CSV로 저장할 표 (설정마다 한 줄)

    def run(stage: str, params: dict) -> dict:
        key = tuple(sorted(params.items()))
        if key not in done:
            start = time.time()
            metrics = dev_metrics(BM25(**params).fit(docs), dev, item_ids)
            seconds = time.time() - start
            done[key] = {"params": params, **metrics}
            rows.append({"stage": stage, **params, **metrics, "seconds": round(seconds, 1)})
            print(f"[{stage}] {params} → R@10 {metrics['recall@10']:.4f}, "
                  f"R@100 {metrics['recall@100']:.4f} ({seconds:.0f}초)")
        return done[key]

    current = dict(BASELINE)
    run("1_baseline", current)
    current = choose([run("2_stem", {**current, "stem": s}) for s in (True, False)], current)
    current = choose([run("3_query_tf", {**current, "query_tf": m}) for m in QUERY_TF_MODES], current)
    current = choose([run("4_k1_b", {**current, "k1": k1, "b": b}) for k1 in K1_GRID for b in B_GRID],
                     current)

    path = OUTPUT_DIR / "metrics" / "bm25_tune.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"표 저장: {path} ({len(rows)}행)")
    print(f"최종 선택: {current}")


if __name__ == "__main__":
    main()
