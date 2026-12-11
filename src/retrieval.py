"""검색 공통 부품 (BM25, Dense가 함께 씀)."""
import os

import numpy as np
from pathlib import Path


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """점수표 [질의 수 × 문서 수] → 질의마다 상위 k개의 (열 번호, 점수). 둘 다 [질의 수 × k], 내림차순.

    1) argpartition: 큰 값 k개를 앞쪽 k칸에 모은다 (k개 안의 순서는 뒤죽박죽). 전체 정렬보다 훨씬 빠르다.
    2) k등 점수와 같은 칸이 k개 밖에도 있으면 (경계 동점) 누가 뽑힐지는 argpartition 구현 마음대로다
       → 그런 줄만 다시 고른다: 더 큰 칸 전부 + 같은 칸은 열 번호가 작은 것부터.
    3) 고른 k개를 (점수 내림차순, 같으면 열 번호 오름차순)으로 정렬한다.
    → 동점은 언제나 열 번호가 작은 쪽이 앞: 컴퓨터·numpy 버전이 달라도 같은 결과 (RRF α = 0.5는 정확한 동점이 흔하다).
    """
    n_docs = scores.shape[1]
    if not 1 <= k <= n_docs:
        raise ValueError(f"k는 1 이상 문서 수({n_docs}) 이하여야 함: {k}")
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    kth = part_scores.min(axis=1)                                     # 질의마다 k등 점수
    cut_tie = (scores == kth[:, None]).sum(axis=1) > (part_scores == kth[:, None]).sum(axis=1)
    for i in np.flatnonzero(cut_tie):                                 # 경계 동점인 줄만 (보통 일부)
        above = np.flatnonzero(scores[i] > kth[i])
        tied = np.flatnonzero(scores[i] == kth[i])[: k - len(above)]
        part[i] = np.concatenate([above, tied])
        part_scores[i] = scores[i, part[i]]
    order = np.lexsort((part, -part_scores), axis=-1)                 # 마지막 키가 1순위: 점수 내림차순 → 열 번호
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(part_scores, order, axis=1)


def _save_npz(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 임시 파일에 다 쓴 뒤 os.replace로 한 번에 바꾼다: 저장이 중간에 끊겨도 최종 경로에는 파일이 생기지 않아
    # "파일이 있으면 끝난 단계" 검사가 깨진 파일을 완료로 착각하지 않는다. (.npz 접미사 유지: savez가 덧붙이지 않게)
    tmp = path.with_name(path.stem + ".partial.npz")
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _load_npz(path: Path, id_key: str, expected_ids: list[str], keys: tuple[str, ...]) -> list[np.ndarray]:
    """npz 읽기 + ID 순서 확인. 순서가 다르면 다른 split·순서의 파일을 섞는 실수 → ValueError."""
    with np.load(path) as f:
        ids = f[id_key].tolist()
        if ids != list(expected_ids):
            raise ValueError(f"{path}: {id_key} 순서가 기대와 다름 (파일 {len(ids)}개, 기대 {len(expected_ids)}개)")
        return [f[key] for key in keys]


def save_run(path: Path, rows: np.ndarray, scores: np.ndarray, query_ids: list[str]) -> None:
    """순위표 저장: rows [질의 수 × 깊이] catalog 행 번호(int32, 1등부터), scores 원래 점수(float32), query_ids 줄 순서."""
    # 모양이 어긋난 채 저장되면 나중에 zip()에서 조용히 잘리므로 저장할 때 막는다
    if rows.shape != scores.shape or rows.shape[0] != len(query_ids):
        raise ValueError(f"rows {rows.shape}, scores {scores.shape}, query_ids {len(query_ids)}개: 모양이 맞지 않음")
    # dtype=str: Series·object 배열이 pickle로 저장되어 읽을 때 터지는 일을 막는다
    _save_npz(path, rows=rows.astype(np.int32), scores=scores.astype(np.float32),
              query_ids=np.asarray(query_ids, dtype=str))


def load_run(path: Path, expected_query_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """순위표 읽기 → (rows, scores). 줄 순서가 expected_query_ids와 다르면 ValueError."""
    rows, scores = _load_npz(path, "query_ids", expected_query_ids, ("rows", "scores"))
    return rows, scores


def save_embeddings(path: Path, embs: np.ndarray, ids: list[str]) -> None:
    """벡터 저장: embs [개수 × 768] float32, ids = 줄 순서대로 item_id 또는 query_id."""
    if embs.shape[0] != len(ids):
        raise ValueError(f"embs {embs.shape}, ids {len(ids)}개: 개수가 맞지 않음")
    _save_npz(path, embs=embs.astype(np.float32), ids=np.asarray(ids, dtype=str))


def load_embeddings(path: Path, expected_ids: list[str]) -> np.ndarray:
    """벡터 읽기. 줄 순서가 expected_ids(catalog·dev·test 순서)와 다르면 ValueError."""
    (embs,) = _load_npz(path, "ids", expected_ids, ("embs",))
    return embs
