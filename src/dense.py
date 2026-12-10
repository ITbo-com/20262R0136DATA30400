"""Dense 검색 (bi-encoder): 질의·상품 토큰 만들기 → BERT 평균 pooling 벡터 → 내적 검색."""
import torch

from src.text import allocate_budget

MODEL_NAME = "sentence-transformers/msmarco-bert-base-dot-v5"  # BERT-base + MS MARCO로만 학습 (Amazon 데이터 없음)
QUERY_MAX_LEN = 512


def pack_query(review_ids: list[list[int]], max_len: int, cls_id: int, sep_id: int, bar_id: int) -> list[int]:
    """리뷰별 토큰 목록 → [CLS] r1 | r2 | ... [SEP] (전체 길이 ≤ max_len).

    예산 = max_len − 2([CLS], [SEP]) − (리뷰 수 − 1)(구분자 "|").
    allocate_budget: 짧은 리뷰는 전부 넣고 남은 몫을 긴 리뷰들이 나눠 갖는다 → 리뷰가 통째로 사라지지 않는다.
    """
    budget = max_len - 2 - (len(review_ids) - 1)
    alloc = allocate_budget([len(r) for r in review_ids], budget)
    ids = [cls_id]
    for i, (review, n) in enumerate(zip(review_ids, alloc)):
        if i > 0:
            ids.append(bar_id)
        ids.extend(review[:n])
    ids.append(sep_id)
    return ids


def pad_batch(id_lists: list[list[int]], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """길이가 다른 토큰 목록들 → (input_ids, attention_mask) [B × 가장 긴 길이]. 빈칸은 pad_id, mask 0."""
    width = max(len(x) for x in id_lists)
    ids = torch.full((len(id_lists), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(id_lists), width), dtype=torch.long)
    for i, x in enumerate(id_lists):
        ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        mask[i, :len(x)] = 1
    return ids, mask


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """토큰 벡터 [B × L × H] → 패딩을 뺀 평균 [B × H]. bf16 합의 오차를 피하려고 float32로 계산."""
    m = mask.unsqueeze(-1).float()
    return (hidden.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
