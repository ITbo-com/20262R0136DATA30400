"""검색 공통 부품 (BM25, Dense가 함께 씀)."""
import numpy as np
from pathlib import Path


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """점수표 [질의 수 × 문서 수] → 질의마다 상위 k개의 (열 번호, 점수). 둘 다 [질의 수 × k], 내림차순.

    1) argpartition: 큰 값 k개를 앞쪽 k칸에 모은다 (k개 안의 순서는 뒤죽박죽). 전체 정렬보다 훨씬 빠르다.
    2) 그 k개만 argsort로 내림차순 정렬한다.
    """
    n_docs = scores.shape[1]
    if not 1 <= k <= n_docs:
        raise ValueError(f"k는 1 이상 문서 수({n_docs}) 이하여야 함: {k}")
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(part_scores, order, axis=1)


def _save_npz(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def _load_npz(path: Path, id_key: str, expected_ids: list[str], keys: tuple[str, ...]) -> list[np.ndarray]:
    """npz 읽기 + ID 순서 확인. 순서가 다르면 다른 split·순서의 파일을 섞는 실수 → ValueError."""
    with np.load(path) as f:
        ids = f[id_key].tolist()
        if ids != list(expected_ids):
            raise ValueError(f"{path}: {id_key} 순서가 기대와 다름 (파일 {len(ids)}개, 기대 {len(expected_ids)}개)")
        return [f[key] for key in keys]


def save_run(path: Path, rows: np.ndarray, scores: np.ndarray, query_ids: list[str]) -> None:
    """순위표 저장: rows [질의 수 × 깊이] catalog 행 번호(int32, 1등부터), scores 원래 점수(float32), query_ids 줄 순서."""
    _save_npz(path, rows=rows.astype(np.int32), scores=scores.astype(np.float32), query_ids=np.asarray(query_ids))


def load_run(path: Path, expected_query_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """순위표 읽기 → (rows, scores). 줄 순서가 expected_query_ids와 다르면 ValueError."""
    rows, scores = _load_npz(path, "query_ids", expected_query_ids, ("rows", "scores"))
    return rows, scores


def save_embeddings(path: Path, embs: np.ndarray, ids: list[str]) -> None:
    """벡터 저장: embs [개수 × 768] float32, ids = 줄 순서대로 item_id 또는 query_id."""
    _save_npz(path, embs=embs.astype(np.float32), ids=np.asarray(ids))


def load_embeddings(path: Path, expected_ids: list[str]) -> np.ndarray:
    """벡터 읽기. 줄 순서가 expected_ids(catalog·dev·test 순서)와 다르면 ValueError."""
    (embs,) = _load_npz(path, "ids", expected_ids, ("embs",))
    return embs
