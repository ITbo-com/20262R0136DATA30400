"""예전 리뷰 붙이기: train 리뷰를 상품 문서에 붙여 검색하면 점수가 얼마나 오르는지를 재순위화 뒤 점수에 더한다.

test 정답의 약 49%는 train에도 나온 상품이라 다른 사람이 쓴 리뷰 5개가 이미 있다. 설명에 없는 말("안 밀려요")이 거기에 있다.
  설명만(q, i)    = BM25(질의, 상품 설명)의 min-max 점수
  합친 문서(q, i) = BM25(질의, 상품 설명 | train 리뷰)의 min-max 점수
  오른 점수(q, i) = 합친 문서 − 설명만
  새 점수         = 순위표 점수(0~1) + WEIGHT × 오른 점수 − 일대일 보정 (src.demand.apply_demand의 bonus)
리뷰 점수를 따로 매겨 더하지 않고 문서에 붙이는 이유: 설명에 이미 있는 단어를 두 번 세지 않는다 (dev 이득이 약 2배).

--votes (최종 제출): 리뷰끼리만 비교한 점수도 더한다. 설명이 길면 붙인 리뷰가 묻혀 오른 점수가 작기 때문이다.
  리뷰끼리(q, i) = softmax(BM25(질의, 상품 i의 train 리뷰만)의 min-max 점수 / VOTE_TEMPERATURE)   질의마다 합 1
  새 점수        = 순위표 점수 + VOTES_WEIGHTS[0] × 오른 점수 + VOTES_WEIGHTS[1] × 리뷰끼리 − 일대일 보정
"""
import numpy as np

from src.fusion import Run
from src.rerank import minmax_rows
from src.text import SEP

WEIGHT = 0.8   # 오른 점수를 더하는 세기. Kaggle에서 0.4 / 0.8 / 1.2 중 최고 (2026-12-12), dev 모의의 좋은 구간은 0.2~1.2
# ↓ 리뷰끼리 비교 (--votes). 설계 전 시험 파일(Kaggle 0.76825)의 값 그대로이고 더 조정하지 않았다
VOTES_WEIGHTS = (0.6, 0.6)                 # (오른 점수, 리뷰끼리 비교한 점수)의 세기
VOTE_BM25 = {"k1": 1.2, "b": 1.0}          # 리뷰 묶음만 색인하는 BM25
VOTE_DEPTH = 59                            # 점수를 나눠 줄 등수
VOTE_TEMPERATURE = 0.2                     # 작을수록 1등에 몰아준다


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


def _values_at(rows: np.ndarray, values: np.ndarray, cand_rows: np.ndarray, n_items: int) -> np.ndarray:
    """상품 rows의 값 values를 후보 자리에 맞춰 꺼낸다 [질의 수 × 후보 수]. rows에 없는 후보는 0."""
    board = np.zeros((len(cand_rows), n_items))
    np.put_along_axis(board, rows.astype(np.int64), values, axis=1)
    return np.take_along_axis(board, cand_rows.astype(np.int64), axis=1)


def review_gain(plain: Run, attached: Run, cand_rows: np.ndarray, n_items: int, batch_size: int = 250) -> np.ndarray:
    """후보마다 오른 점수 [질의 수 × 후보 수] = 합친 문서 점수 − 설명만 점수. 세 입력은 같은 질의 순서여야 한다."""
    counts = {len(plain[0]), len(attached[0]), len(cand_rows)}
    if len(counts) != 1:
        raise ValueError(f"질의 수가 다름: 설명만 {len(plain[0])}, 합친 문서 {len(attached[0])}, 후보 {len(cand_rows)}")
    parts = []
    for start in range(0, len(cand_rows), batch_size):   # 점수판이 [묶음 × 상품 수]라 나눠서 만든다
        part = slice(start, start + batch_size)
        before, after = (_values_at(run[0][part], minmax_rows(run[1][part]), cand_rows[part], n_items)
                         for run in (plain, attached))
        parts.append(after - before)
    return np.vstack(parts)


def review_votes(run: Run, cand_rows: np.ndarray, n_items: int, batch_size: int = 250) -> np.ndarray:
    """후보마다 리뷰끼리 비교한 점수 [질의 수 × 후보 수]. run = 예전 리뷰만 검색한 순위표 (행 = 그 리뷰의 상품).

    질의마다 1점을 run의 상품들에 softmax로 나눠 준다. run에 없는 후보는 0.
    점수가 모두 같은 질의는 나눠 주지 않는다: 맞는 단어가 없어 순서가 행 번호 순일 뿐이다 (src.demand와 같은 규칙).
    """
    if len(run[0]) != len(cand_rows):
        raise ValueError(f"질의 수가 다름: 리뷰 순위표 {len(run[0])}, 후보 {len(cand_rows)}")
    scaled = minmax_rows(run[1])
    votes = np.exp(scaled / VOTE_TEMPERATURE)
    votes = np.where(scaled.max(axis=1, keepdims=True) > 0, votes / votes.sum(axis=1, keepdims=True), 0.0)
    return np.vstack([_values_at(run[0][start:start + batch_size], votes[start:start + batch_size],
                                 cand_rows[start:start + batch_size], n_items)
                      for start in range(0, len(cand_rows), batch_size)])
