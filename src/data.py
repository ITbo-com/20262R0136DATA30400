"""데이터 파일 로딩과 리뷰 텍스트 정리."""
import html
import json
import re
from pathlib import Path

from src.utils import get_data_dir

_TAG_RE = re.compile(r"<[^>]+>")
_VIDEO_RE = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_SPACE_RE = re.compile(r"\s+")


def _resolve(name: str, data_dir: Path | None) -> Path:
    return Path(data_dir or get_data_dir()) / name


def _load_json(name: str, data_dir: Path | None) -> list[dict]:
    with _resolve(name, data_dir).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_catalog(data_dir: Path | None = None) -> list[dict]:
    """상품 5만 개 메타데이터 (item_id, title, store, features, description)."""
    return _load_json("catalog.json", data_dir)


def load_train(data_dir: Path | None = None) -> list[dict]:
    """학습 인스턴스 2만 건 (query_id, item_id, category_path, reviews)."""
    return _load_json("train_gold.json", data_dir)


def load_test(data_dir: Path | None = None) -> list[dict]:
    """테스트 인스턴스 19,858건 (query_id, reviews)."""
    return _load_json("test_queries.json", data_dir)


def load_taxonomy(data_dir: Path | None = None) -> list[str]:
    """카테고리 경로 500개 ("상위 > ... > 리프" 형식)."""
    with _resolve("category_taxonomy.txt", data_dir).open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def clean_text(text: str) -> str:
    """HTML 태그·VIDEOID 마커 제거 → 엔티티 복원 → 공백 정리.

    태그를 엔티티 복원보다 먼저 지워야 "&lt;" 같은 원래 글자가 태그로 오인되지 않는다.
    대소문자·불용어 처리는 방법마다 다르므로 여기서 하지 않는다.
    """
    text = _TAG_RE.sub(" ", text)
    text = _VIDEO_RE.sub(" ", text)
    text = html.unescape(text)
    return _SPACE_RE.sub(" ", text).strip()
