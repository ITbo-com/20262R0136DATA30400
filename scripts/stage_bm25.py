"""[1] BM25 검색.

--grid: dev에서 k1·b·query_tf를 격자 탐색해 출력만 한다 (좋은 값을 configs/solution.yaml에 반영).
저장: bm25_{trainpart,dev,test,test_seen}.npz (결과가 없는 split만 계산)
제출: bm25.csv(후보 풀 적용), bm25_fullpool.csv(풀 미적용 — 'test 정답은 train 정답 밖' 가정을 Kaggle로 검증)
실행: python -m scripts.stage_bm25 [--grid] [--debug] [--force]
"""
import itertools

from src.bm25 import BM25, topk_search
from src.pipeline import start_stage
from src.runs import Run, run_recall
from src.text import item_text, query_text
from src.utils import TOP_K


def main() -> None:
    stage, args = start_stage(__doc__, lambda p: p.add_argument(
        "--grid", action="store_true", help="dev에서 k1·b·query_tf 격자 탐색 (저장 안 함)"))
    cfg, data = stage.cfg["bm25"], stage.data
    todo = ["dev"] if args.grid else stage.todo("bm25")  # 격자 탐색은 dev만 쓴다
    if not todo:
        return
    bm25 = BM25(cfg["k1"], cfg["b"]).fit([item_text(it, cfg["title_repeat"]) for it in data.catalog])
    texts = {s: [query_text(q["reviews"]) for q in data.queries[s]] for s in todo}

    if args.grid:
        gold, results = data.gold("dev"), []
        for tf in cfg["grid"]["query_tf"]:
            q_dev = bm25.transform_queries(texts["dev"], binary=tf == "binary")
            for k1, b in itertools.product(cfg["grid"]["k1"], cfg["grid"]["b"]):
                idx, sc = topk_search(bm25.set_params(k1, b), q_dev, data.pools["dev"], TOP_K)
                recall = run_recall(Run(data.query_ids("dev"), idx, sc), data.item_ids, gold)
                results.append((recall, k1, b, tf))
                print(f"k1={k1} b={b} query_tf={tf}: dev Recall@10 = {recall:.4f}")
        best = max(results)
        print(f"최고: k1={best[1]} b={best[2]} query_tf={best[3]} ({best[0]:.4f}) → configs/solution.yaml에 반영하세요")
        return

    binary = cfg["query_tf"] == "binary"
    q_mats = {s: bm25.transform_queries(texts[s], binary) for s in todo}
    for s in todo:
        idx, sc = topk_search(bm25, q_mats[s], data.pools[s], cfg["topk"])
        run = Run(data.query_ids(s), idx, sc)
        stage.save("bm25", s, run)
        if s == "dev":
            stage.evaluate("bm25", run, ks=(10, 50, 100, 200))
        elif s == "test":
            stage.submit("bm25", run)

    # 후보 풀 가정 검증용: 5만 개 전체에서 검색 (dev 점수 + Kaggle 제출 파일)
    for s in ("dev", "test"):
        if s not in todo:
            continue
        idx, sc = topk_search(bm25, q_mats[s], None, TOP_K)
        full = Run(data.query_ids(s), idx, sc)
        if s == "dev":
            stage.evaluate("bm25_fullpool", full)
        else:
            stage.submit("bm25_fullpool", full)


if __name__ == "__main__":
    main()
