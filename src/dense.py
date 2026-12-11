"""Dense 검색 (bi-encoder): 질의·상품 토큰 만들기 → BERT 평균 pooling 벡터 → 내적 검색."""
import contextlib
import itertools

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.retrieval import top_k
from src.text import allocate_budget, item_text, review_texts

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
    # 행마다 torch.tensor를 만들면 느려서(배치 256개에 십수 ms) numpy로 한 번에 채운다. 결과(값·dtype·모양)는 같다.
    # mask[i, j] = j < len(i번째) → 불리언 마스크 대입은 행 순서대로 채우므로 각 행 앞쪽 칸에 그 행의 토큰이 차례로 들어간다.
    lengths = np.fromiter((len(x) for x in id_lists), dtype=np.int64, count=len(id_lists))
    mask = np.arange(lengths.max()) < lengths[:, None]
    ids = np.full(mask.shape, pad_id, dtype=np.int64)
    ids[mask] = np.fromiter(itertools.chain.from_iterable(id_lists), dtype=np.int64, count=int(lengths.sum()))
    return torch.from_numpy(ids), torch.from_numpy(mask.astype(np.int64))


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """토큰 벡터 [B × L × H] → 패딩을 뺀 평균 [B × H]. bf16 합의 오차를 피하려고 float32로 계산."""
    m = mask.unsqueeze(-1).float()
    return (hidden.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def load_model(name: str = MODEL_NAME, device: str = "cpu"):
    """(토크나이저, BERT). pooler 층은 쓰지 않으므로 만들지 않는다 (평균 pooling을 직접 함)."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name, add_pooling_layer=False).to(device)
    return tokenizer, model


def special_ids(tokenizer) -> tuple[int, int, int]:
    """([CLS], [SEP], 리뷰 구분자 "|")의 토큰 id."""
    return tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.convert_tokens_to_ids("|")


def tokenize_reviews(tokenizer, queries: list[dict]) -> list[list[list[int]]]:
    """질의마다 리뷰별 토큰 목록 (special token 없이). 모든 리뷰를 한 번에 토큰화한 뒤 질의별로 다시 나눈다."""
    texts = [review_texts(q) for q in queries]
    flat = tokenizer([t for ts in texts for t in ts], add_special_tokens=False)["input_ids"]
    out, pos = [], 0
    for ts in texts:
        out.append(flat[pos:pos + len(ts)])
        pos += len(ts)
    return out


def query_ids(tokenizer, queries: list[dict], max_len: int = QUERY_MAX_LEN) -> list[list[int]]:
    """질의(리뷰 전부) → [CLS] r1 | ... [SEP] 토큰 목록."""
    special = special_ids(tokenizer)
    return [pack_query(reviews, max_len, *special) for reviews in tokenize_reviews(tokenizer, queries)]


def item_ids(tokenizer, items: list[dict], max_len: int) -> list[list[int]]:
    """상품 → item_text를 max_len 토큰([CLS], [SEP] 포함)에서 자른 토큰 목록."""
    return tokenizer([item_text(it) for it in items], truncation=True, max_length=max_len)["input_ids"]


def autocast(device):
    """CUDA면 bf16 자동 혼합 정밀도, CPU면 아무것도 하지 않음 (fp32)."""
    if torch.device(device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def embed(model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """BERT 토큰 벡터 → 평균 pooling 문장 벡터 [B × H] (float32)."""
    hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
    return mean_pool(hidden, mask)


@torch.no_grad()
def encode(model, id_lists: list[list[int]], batch_size: int = 128, device="cpu", pad_id: int = 0) -> np.ndarray:
    """토큰 목록들 → 벡터 [N × H] (float32 numpy), 입력 순서 그대로.

    길이가 비슷한 것끼리 묶으면 패딩이 줄어 빨라진다 → 길이순으로 정렬해 인코딩한 뒤 원래 자리에 써 넣는다.
    """
    model.eval()
    order = np.argsort([len(x) for x in id_lists], kind="stable")
    out = None
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        ids, mask = pad_batch([id_lists[i] for i in rows], pad_id)
        with autocast(device):
            vecs = embed(model, ids.to(device), mask.to(device))
        if out is None:
            out = np.empty((len(id_lists), vecs.shape[1]), dtype=np.float32)
        out[rows] = vecs.float().cpu().numpy()
    return out


def search(query_embs: np.ndarray, item_embs: np.ndarray, k: int,
           batch_size: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """내적 점수 상위 k개의 (상품 행 번호, 점수). BM25.search와 같은 모양 [질의 수 × k]."""
    all_indices, all_scores = [], []
    for start in range(0, len(query_embs), batch_size):
        scores = query_embs[start:start + batch_size] @ item_embs.T     # [묶음 × 상품 수]
        indices, values = top_k(scores, k)
        all_indices.append(indices)
        all_scores.append(values)
    return np.vstack(all_indices), np.vstack(all_scores)


def ranked_item_ids(query_embs: np.ndarray, item_embs: np.ndarray, item_id_list: list[str], k: int) -> list[list[str]]:
    """질의마다 상위 k개 item_id. 행 번호 → ID 변환은 여기 한 곳에서만 한다."""
    indices, _ = search(query_embs, item_embs, k)
    return [[item_id_list[i] for i in row] for row in indices]
