"""여러 검색 결과를 Reciprocal Rank Fusion(RRF)으로 합쳐 후보를 만든다.

RRF는 점수 크기가 아니라 순위만 쓰므로, 점수 단위가 전혀 다른 BM25와 dense를 그대로 합칠 수 있다.
다만 RRF만 쓰면 한 결과에서만 1등인 상품(예: BM25만 잡은 모델 번호 일치)이 여러 결과에서 미지근한
상품들에 밀려 후보에서 빠질 수 있다. 그래서 결과마다 상위 keep_top개는 반드시 남긴다.

[문제지] TODO 1곳을 채운다. 확인: python -m pytest tests/test_candidates.py
"""
import numpy as np

from src.runs import Run


def rrf_fuse(runs: list[Run], k_rrf: int = 60, topk: int = 50, keep_top: int = 0) -> Run:
    """상품 점수 = Σ_runs 1/(k_rrf + 순위), 순위는 1부터. 질의마다 topk개를 RRF 점수순으로.

    할 일 (질의 i마다):
      1. 모든 run의 query_ids가 같지 않으면 ValueError.
      2. dict로 상품별 RRF 점수를 누적: for run: for rank, j in enumerate(run.item_idx[i].tolist(), start=1)
      3. 점수 내림차순(동점이면 상품 번호 오름차순)으로 정렬. 후보가 topk개보다 적으면 ValueError.
      4. keep = 각 run의 상위 keep_top개 상품 집합 (반드시 포함). len(keep) > topk면 ValueError.
      5. 남은 자리(topk − len(keep))를 keep에 없는 상품으로 RRF 순서대로 채운다.
      6. 고른 topk개를 RRF 점수순으로 idx[i], scores[i]에 넣는다.
    확인: [1,2,3]과 [2,4,1]을 합치면 [2,1,4] 순서. keep_top 예시는 tests/test_candidates.py 참고.
    생각해 볼 것: keep_top이 없으면 'BM25 1등, dense 두 결과에는 없음'인 상품은 RRF 점수가 1/61뿐이다.
                  세 결과 모두 30등인 상품(3/90)과 비교해 보라.
    """
    raise NotImplementedError("TODO: rrf_fuse")
