"""예전 리뷰 붙이기: train 리뷰를 상품 문서에 붙여 검색하면 점수가 얼마나 오르는지를 재순위화 뒤 점수에 더한다.

test 정답의 약 49%는 train에도 나온 상품이라 다른 사람이 쓴 리뷰 5개가 이미 있다. 설명에 없는 말("안 밀려요")이 거기에 있다.
  설명만(q, i)    = BM25(질의, 상품 설명)의 min-max 점수
  합친 문서(q, i) = BM25(질의, 상품 설명 | train 리뷰)의 min-max 점수
  오른 점수(q, i) = 합친 문서 − 설명만
  새 점수         = 순위표 점수(0~1) + WEIGHT × 오른 점수 − 일대일 보정 (src.demand.apply_demand의 bonus)
리뷰 점수를 따로 매겨 더하지 않고 문서에 붙이는 이유: 설명에 이미 있는 단어를 두 번 세지 않는다 (dev 이득이 약 2배).
"""
import numpy as np

from src.fusion import Run
from src.rerank import minmax_rows
from src.text import SEP

WEIGHT = 0.8   # 오른 점수를 더하는 세기. Kaggle에서 0.4 / 0.8 / 1.2 중 최고 (2026-12-12), dev 모의의 좋은 구간은 0.2~1.2


def attach_reviews(docs: list[str], rows, reviews: list[str]) -> list[str]:
    """docs[rows[j]] 뒤에 reviews[j]를 붙인 새 문서 목록. 나머지 문서와 원래 목록은 그대로."""
    if len(rows) != len(reviews):
        raise ValueError(f"상품 {len(rows)}개, 리뷰 묶음 {len(reviews)}개: 개수가 같아야 함")
    if len(set(int(r) for r in rows)) != len(rows):
        raise ValueError("같은 상품에 리뷰를 두 번 붙이려 함 (train 정답 상품은 모두 달라야 함)")
    out = list(docs)
    for row, review in zip(rows, reviews):
        out[row] = SEP.join(text for text in (out[row], review) if text)
    return out


def _scores_at(run: Run, cand_rows: np.ndarray, n_items: int) -> np.ndarray:
    """순위표의 min-max 점수를 후보 자리에 맞춰 꺼낸다 [질의 수 × 후보 수]. 순위표에 없는 후보는 0."""
    board = np.zeros((len(cand_rows), n_items))
    np.put_along_axis(board, run[0].astype(np.int64), minmax_rows(run[1]), axis=1)
    return np.take_along_axis(board, cand_rows.astype(np.int64), axis=1)


def review_gain(plain: Run, attached: Run, cand_rows: np.ndarray, n_items: int, batch_size: int = 250) -> np.ndarray:
    """후보마다 오른 점수 [질의 수 × 후보 수] = 합친 문서 점수 − 설명만 점수. 세 입력은 같은 질의 순서여야 한다."""
    counts = {len(plain[0]), len(attached[0]), len(cand_rows)}
    if len(counts) != 1:
        raise ValueError(f"질의 수가 다름: 설명만 {len(plain[0])}, 합친 문서 {len(attached[0])}, 후보 {len(cand_rows)}")
    parts = []
    for start in range(0, len(cand_rows), batch_size):   # 점수판이 [묶음 × 상품 수]라 나눠서 만든다
        part = slice(start, start + batch_size)
        before, after = (_scores_at((run[0][part], run[1][part]), cand_rows[part], n_items) for run in (plain, attached))
        parts.append(after - before)
    return np.vstack(parts)
