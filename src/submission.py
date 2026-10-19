"""Kaggle 제출 CSV 작성과 형식 검사 (공식 dummy_baseline.ipynb의 검사 항목과 동일)."""
import csv
from pathlib import Path

from src.utils import TOP_K

FIELDNAMES = ["query_id"] + [f"item_id_{rank}" for rank in range(1, TOP_K + 1)]


def write_submission(predictions: dict[str, list[str]], query_ids: list[str], path: Path) -> None:
    """query_ids 순서대로 기록. 개수가 틀린 query가 있으면 파일을 만들기 전에 ValueError."""
    for qid in query_ids:
        if len(predictions[qid]) != TOP_K:
            raise ValueError(f"{qid}: 상품이 {len(predictions[qid])}개 (필요: {TOP_K}개)")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDNAMES)
        for qid in query_ids:
            writer.writerow([qid, *predictions[qid]])


def validate_submission(path: Path, query_ids: list[str], catalog_ids: set[str]) -> None:
    """형식이 하나라도 어긋나면 ValueError."""
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    if header != FIELDNAMES:
        raise ValueError(f"헤더 불일치: {header}")
    if len(rows) != len(query_ids):
        raise ValueError(f"행 수 불일치: {len(rows)} (필요: {len(query_ids)})")
    if [row[0] for row in rows] != list(query_ids):
        raise ValueError("query_id 순서가 test_queries.json과 다름")
    for row in rows:
        items = row[1:]
        if len(items) != TOP_K or len(set(items)) != TOP_K:
            raise ValueError(f"{row[0]}: 서로 다른 상품 {TOP_K}개가 아님")
        unknown = [item for item in items if item not in catalog_ids]
        if unknown:
            raise ValueError(f"{row[0]}: 카탈로그에 없는 상품 ID {unknown}")
