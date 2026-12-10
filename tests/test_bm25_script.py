from scripts.bm25 import dev_metrics, predict_item_ids
from src.bm25 import BM25

ITEM_IDS = ["A", "B", "C"]
DOCS = ["red apple", "green apple apple", "red car"]   # 행 0 = A, 1 = B, 2 = C


def fitted() -> BM25:
    return BM25(stem=False).fit(DOCS)


def test_predict_item_ids_maps_rows_to_ids():
    ranked = predict_item_ids(fitted(), ["apple", "red car"], ITEM_IDS, k=2)
    assert ranked == [["B", "A"], ["C", "A"]]


def test_dev_metrics_reports_recall_per_k():
    dev = [
        {"query_id": "q1", "item_id": "B", "reviews": [{"text": "apple"}, {"text": "apple again"}]},
        {"query_id": "q2", "item_id": "A", "reviews": [{"text": "red car"}]},
    ]
    # q1 → B가 1등 (정답), q2 → C, A 순서 (정답 A는 2등)
    assert dev_metrics(fitted(), dev, ITEM_IDS, ks=(1, 2)) == {"recall@1": 0.5, "recall@2": 1.0}
