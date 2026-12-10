"""BM25 검색: dev 채점 + test 제출 파일 작성.

실행: python -m scripts.bm25
결과: outputs/metrics/bm25.json (dev 점수), outputs/submissions/bm25.csv (Kaggle 제출용)
"""
import json

from src.bm25 import BM25
from src.data import load_catalog, load_test, load_train
from src.evaluate import recall_at_k
from src.splits import load_dev_query_ids
from src.submission import validate_submission, write_submission
from src.text import item_text, query_text
from src.utils import OUTPUT_DIR, SEED, TOP_K, set_seed

# 최종 파라미터 (dev 실험 scripts.bm25_tune으로 고른 값을 옮겨 적는다)
PARAMS = {"k1": 1.2, "b": 0.75, "stem": True, "query_tf": "raw"}
# Recall@10: 공식 지표 / Recall@100: 다음 단계 후보 생성기로서의 실력
EVAL_KS = (10, 100)


def load_dev_queries() -> list[dict]:
    """train 인스턴스 중 dev split에 속한 2,000건 (로컬 채점용)."""
    dev_ids = set(load_dev_query_ids())
    return [q for q in load_train() if q["query_id"] in dev_ids]


def predict_item_ids(bm25: BM25, queries: list[str], item_ids: list[str], k: int) -> list[list[str]]:
    """질의 문자열들 → 질의마다 상위 k개 item_id.

    BM25는 W 행렬의 행 번호를 돌려준다. 행 번호 → item_id 변환은 여기 한 곳에서만 한다.
    (item_ids는 fit에 넣은 문서와 같은 순서여야 한다)
    """
    indices, _ = bm25.search(queries, k)
    return [[item_ids[i] for i in row] for row in indices]


def dev_metrics(bm25: BM25, dev: list[dict], item_ids: list[str],
                ks: tuple[int, ...] = EVAL_KS) -> dict[str, float]:
    """dev 질의로 Recall@k들을 계산. 가장 큰 k만큼 한 번만 검색하고 앞부분을 잘라 쓴다."""
    ranked = predict_item_ids(bm25, [query_text(q) for q in dev], item_ids, k=max(ks))
    preds = {q["query_id"]: items for q, items in zip(dev, ranked)}
    gold = {q["query_id"]: q["item_id"] for q in dev}
    return {f"recall@{k}": recall_at_k(preds, gold, k=k) for k in ks}


def main() -> None:
    set_seed(SEED)
    catalog = load_catalog()
    item_ids = [item["item_id"] for item in catalog]   # 행 번호 순서 = catalog 순서
    bm25 = BM25(**PARAMS).fit([item_text(item) for item in catalog])
    print(f"BM25 색인 완료: 상품 {len(item_ids):,}개, 단어장 {len(bm25.vectorizer.vocabulary_):,}개, {PARAMS}")

    # 1) dev 채점 → metrics 파일
    dev = load_dev_queries()
    metrics = dev_metrics(bm25, dev, item_ids)
    for name, value in metrics.items():
        print(f"dev {name}: {value:.4f} ({len(dev):,}건)")
    metrics_path = OUTPUT_DIR / "metrics" / "bm25.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps({"params": PARAMS, "n_dev": len(dev), **metrics}, indent=2),
                            encoding="utf-8")

    # 2) test 예측 → 제출 파일 → 형식 검사
    test = load_test()
    test_ids = [q["query_id"] for q in test]
    ranked = predict_item_ids(bm25, [query_text(q) for q in test], item_ids, k=TOP_K)
    path = OUTPUT_DIR / "submissions" / "bm25.csv"
    write_submission(dict(zip(test_ids, ranked)), test_ids, path)
    validate_submission(path, test_ids, set(item_ids))
    print(f"제출 파일 저장 및 형식 검사 통과: {path} ({len(test_ids):,}행)")


if __name__ == "__main__":
    main()
