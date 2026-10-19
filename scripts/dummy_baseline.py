"""랜덤 베이스라인: 데이터 → 예측 → 제출 파일 → 형식 검사 흐름 확인용.

공식 dummy_baseline.ipynb와 같은 방식(시드 42, query마다 rng.sample)으로 테스트 예측을 만든다.
실행: python -m scripts.dummy_baseline
"""
import random

from src.data import load_catalog, load_test, load_train
from src.evaluate import recall_at_k
from src.splits import load_dev_query_ids
from src.submission import validate_submission, write_submission
from src.utils import OUTPUT_DIR, SEED, STUDENT_ID, TOP_K, set_seed


def random_predictions(query_ids: list[str], catalog_ids: list[str], k: int,
                       rng: random.Random) -> dict[str, list[str]]:
    """각 query마다 카탈로그에서 서로 다른 상품 k개를 무작위로 뽑는다."""
    return {qid: rng.sample(catalog_ids, k) for qid in query_ids}


def main() -> None:
    set_seed(SEED)
    catalog_ids = [item["item_id"] for item in load_catalog()]
    test_ids = [q["query_id"] for q in load_test()]

    # 1) 테스트 예측 → 제출 파일 작성 → 형식 검사
    test_preds = random_predictions(test_ids, catalog_ids, TOP_K, random.Random(SEED))
    path = OUTPUT_DIR / f"{STUDENT_ID}_final.csv"
    write_submission(test_preds, test_ids, path)
    validate_submission(path, test_ids, set(catalog_ids))
    print(f"제출 파일 저장 및 형식 검사 통과: {path} ({len(test_ids):,}행)")

    # 2) dev split으로 로컬 Recall@10 채점 (랜덤이면 약 0.0002가 정상)
    dev_ids = set(load_dev_query_ids())
    gold = {q["query_id"]: q["item_id"] for q in load_train() if q["query_id"] in dev_ids}
    dev_preds = random_predictions(sorted(gold), catalog_ids, TOP_K, random.Random(SEED))
    print(f"dev Recall@{TOP_K}: {recall_at_k(dev_preds, gold):.4f} ({len(gold):,}건)")


if __name__ == "__main__":
    main()
