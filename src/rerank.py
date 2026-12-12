"""cross-encoder 재순위화 (스펙 4·6절): (리뷰, 상품) 입력 만들기 → 점수 → 다시 줄 세우기, 점수 파일.

입력 방식 두 가지:
  joint  (합쳐 읽기)   [CLS] r1 | r2 | r3 | r4 | r5 [SEP] 상품 [SEP]   → 질의-상품 한 쌍에 입력 1개
  single (리뷰 하나씩) [CLS] r_i [SEP] 상품 [SEP] × 리뷰 5개            → 점수 = 5개 logit의 평균
"""
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.dense import autocast, pack_query, pad_batch
from src.retrieval import _save_npz
from src.text import item_text

LAYOUTS = ("joint", "single")
MAX_LEN = 512          # BERT 위치 임베딩 한도 = 입력 전체 길이
REVIEW_SHARE = 256     # 리뷰 쪽 기본 몫. 내용 자리 509 = 리뷰 256 + 상품 253
CHUNK_INPUTS = 16384   # 채점할 때 한 번에 만드는 입력 수 (test 입력 수백만 개를 한꺼번에 만들면 메모리가 모자란다)

Pair = tuple[list[int], list[int]]   # (input_ids, token_type_ids)


def split_budget(review_len: int, item_len: int, max_len: int = MAX_LEN,
                 review_share: int = REVIEW_SHARE) -> tuple[int, int]:
    """(리뷰 쪽 길이, 상품 쪽 길이) → (리뷰 쪽에 남길 길이, 상품 쪽에 남길 길이).

    내용 자리 = max_len − 3 ([CLS], [SEP] 2개). 기본은 리뷰 review_share, 상품 나머지.
    한쪽이 몫을 다 안 쓰면 남는 자리를 상대가 쓴다 (상품이 짧으면 리뷰가, 리뷰가 짧으면 상품이 더 가져감).
    """
    room = max_len - 3
    if not 0 <= review_share <= room:
        raise ValueError(f"review_share는 0~{room} 사이여야 함 (max_len {max_len}): {review_share}")
    review_cap = max(review_share, room - item_len)
    review_used = min(review_len, review_cap)
    item_used = min(item_len, room - review_used)
    return review_used, item_used


def _assemble(first: list[int], item: list[int], sep_id: int) -> Pair:
    """앞부분([CLS] … [SEP]) + 상품 토큰 + [SEP] → (input_ids, token_type_ids).

    token type: 앞부분 0, 상품과 마지막 [SEP]은 1 (MS MARCO 학습 때의 "질문, 문서" 순서 그대로).
    """
    return first + item + [sep_id], [0] * len(first) + [1] * (len(item) + 1)


def joint_input(review_ids: list[list[int]], item: list[int], special: tuple[int, int, int],
                max_len: int = MAX_LEN, review_share: int = REVIEW_SHARE) -> Pair:
    """합쳐 읽기: [CLS] r1 | … | r5 [SEP] 상품 [SEP].

    리뷰 쪽 길이 = 리뷰 토큰 합 + 구분자 수. 리뷰 쪽이 잘리면 리뷰끼리는 pack_query(water-filling)로 나눈다
    → 짧은 리뷰는 전부 남고 리뷰가 통째로 사라지지 않는다 (Dense 질의와 같은 규칙).
    """
    cls_id, sep_id, bar_id = special
    if not review_ids:
        raise ValueError("리뷰가 하나도 없음")
    review_len = sum(len(r) for r in review_ids) + len(review_ids) - 1
    review_used, item_used = split_budget(review_len, len(item), max_len, review_share)
    if review_used < len(review_ids) - 1:
        raise ValueError(f"리뷰 쪽 몫 {review_used} < 구분자 {len(review_ids) - 1}개: review_share를 늘릴 것")
    first = pack_query(review_ids, review_used + 2, cls_id, sep_id, bar_id)   # 길이 = review_used + 2
    return _assemble(first, item[:item_used], sep_id)


def single_inputs(review_ids: list[list[int]], item: list[int], special: tuple[int, int, int],
                  max_len: int = MAX_LEN, review_share: int = REVIEW_SHARE) -> list[Pair]:
    """리뷰 하나씩: 리뷰마다 [CLS] r_i [SEP] 상품 [SEP]. 리뷰가 짧을수록 상품을 더 많이 남긴다."""
    cls_id, sep_id, _ = special
    out = []
    for review in review_ids:
        review_used, item_used = split_budget(len(review), len(item), max_len, review_share)
        out.append(_assemble([cls_id, *review[:review_used], sep_id], item[:item_used], sep_id))
    return out


def pair_inputs(layout: str, review_ids: list[list[int]], item: list[int], special: tuple[int, int, int],
                max_len: int = MAX_LEN, review_share: int = REVIEW_SHARE) -> list[Pair]:
    """질의-상품 한 쌍의 입력들: joint면 1개, single이면 리뷰 수만큼."""
    if layout == "joint":
        return [joint_input(review_ids, item, special, max_len, review_share)]
    if layout == "single":
        return single_inputs(review_ids, item, special, max_len, review_share)
    raise ValueError(f"layout은 {LAYOUTS} 중 하나: {layout!r}")


def item_tokens(tokenizer, catalog: list[dict], max_len: int = MAX_LEN) -> list[list[int]]:
    """상품마다 item_text 토큰 (special token 없이, 최대 max_len − 3개 = 상품 쪽이 쓸 수 있는 가장 긴 길이).

    잘릴 때는 앞을 남긴다 → 필드 순서(title, store, features, description)상 description 끝부터 잘린다.
    """
    texts = [item_text(item) for item in catalog]
    return tokenizer(texts, add_special_tokens=False, truncation=True, max_length=max_len - 3)["input_ids"]


def load_reranker(name: str, device: str = "cpu"):
    """(토크나이저, 점수 1개를 내는 BERT 분류 모델). name = Hugging Face 모델 이름 또는 저장한 폴더."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, dtype=torch.float32).to(device)
    if model.config.num_labels != 1:
        raise ValueError(f"{name}: 점수 1개를 내는 모델이 아님 (num_labels={model.config.num_labels})")
    if model.config.model_type != "bert":
        raise ValueError(f"{name}: BERT 모델이 아님 (model_type={model.config.model_type}) — pair_logits가 model.bert를 쓴다")
    if tokenizer.convert_tokens_to_ids("|") == tokenizer.unk_token_id:
        raise ValueError(f"{name}: 리뷰 구분자 '|'가 단어장에 없음")
    return tokenizer, model


def pad_pairs(pairs: list[Pair], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """입력들 → (input_ids, token_type_ids, attention_mask) [B × 가장 긴 길이]."""
    ids, mask = pad_batch([p[0] for p in pairs], pad_id)
    types, _ = pad_batch([p[1] for p in pairs], 0)
    return ids, types, mask


def pair_logits(model, ids: torch.Tensor, types: torch.Tensor, mask: torch.Tensor, device="cpu") -> torch.Tensor:
    """입력 [B × L] → 점수(logit) [B] float32. 학습과 채점이 같이 쓴다.

    BERT 본체는 CUDA에서 bf16(빠름), 마지막 점수층(classifier)만 float32로 계산한다.
    bf16 점수는 유효숫자가 약 3자리라(5~8 근처 간격 0.03) 후보 수백 개 안에 가짜 동점이 많이 생기기 때문.
    (BertForSequenceClassification.forward와 같은 계산: bert → pooler 출력 → dropout → classifier)
    """
    with autocast(device):
        pooled = model.bert(input_ids=ids, token_type_ids=types, attention_mask=mask).pooler_output
    return model.classifier(model.dropout(pooled.float())).squeeze(-1)


@torch.no_grad()
def score(model, pairs: list[Pair], batch_size: int = 256, device="cpu", pad_id: int = 0) -> np.ndarray:
    """입력들 → 점수 [N] (float32 numpy), 입력 순서 그대로.

    길이가 비슷한 것끼리 묶으면 패딩이 줄어 빨라진다 → 길이순으로 정렬해 계산한 뒤 원래 자리에 써 넣는다 (Dense encode와 같음).
    """
    was_training = model.training      # 채점 뒤에 원래 모드(학습/평가)로 되돌린다
    model.eval()
    order = np.argsort([len(p[0]) for p in pairs], kind="stable")
    out = np.empty(len(pairs), dtype=np.float32)
    try:
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            ids, types, mask = pad_pairs([pairs[i] for i in rows], pad_id)
            out[rows] = pair_logits(model, ids.to(device), types.to(device), mask.to(device), device).cpu().numpy()
    finally:
        model.train(was_training)
    return out


def score_candidates(model, review_ids: list[list[list[int]]], items: list[list[int]], cand_rows: np.ndarray,
                     layout: str, special: tuple[int, int, int], max_len: int = MAX_LEN,
                     review_share: int = REVIEW_SHARE, batch_size: int = 256, device="cpu",
                     pad_id: int = 0) -> tuple[np.ndarray, np.ndarray | None]:
    """질의마다 후보 [Q × K] 채점 → (scores [Q × K], review_scores [Q × K × 리뷰 수] 또는 None).

    review_ids[q]: 질의 q의 리뷰별 토큰, items[행 번호]: 상품 토큰, cand_rows: 후보의 catalog 행 번호.
    single이면 scores = 리뷰별 점수의 평균이고, 리뷰별 점수(review_scores)도 돌려준다 (LTR feature용).
    입력이 수백만 개라 질의 묶음마다 만들어 채점한다 (CHUNK_INPUTS개 정도씩).
    """
    n_queries, k = cand_rows.shape
    per = 1
    if layout == "single":
        counts = {len(r) for r in review_ids}
        if len(counts) != 1:
            raise ValueError(f"질의마다 리뷰 수가 같아야 함 (리뷰별 점수 표 모양): {sorted(counts)}")
        per = counts.pop()
    raw = np.empty((n_queries, k, per), dtype=np.float32)
    step = max(1, CHUNK_INPUTS // (k * per))
    for start in range(0, n_queries, step):
        end = min(start + step, n_queries)
        pairs = [x for q in range(start, end) for row in cand_rows[q]
                 for x in pair_inputs(layout, review_ids[q], items[row], special, max_len, review_share)]
        raw[start:end] = score(model, pairs, batch_size, device, pad_id).reshape(end - start, k, per)
    # NaN이 하나라도 있으면 min-max가 그 행을 모두 0으로 만들어, 재순위화가 조용히 하이브리드 순서로 되돌아간다 → 멈춘다
    if not np.isfinite(raw).all():
        raise RuntimeError(f"cross-encoder 점수에 NaN/inf {int((~np.isfinite(raw)).sum())}개 (학습 발산?) → 멈춤")
    return raw.mean(axis=2), (raw if layout == "single" else None)


def minmax_rows(scores: np.ndarray) -> np.ndarray:
    """질의(행)마다 (점수 − 최소) / (최대 − 최소) → 1등 1, 꼴찌 0. 최대 = 최소이면 그 행은 모두 0 (src.fusion.convex와 같은 식)."""
    s = scores.astype(np.float64)
    low = s.min(axis=1, keepdims=True)
    span = s.max(axis=1, keepdims=True) - low
    return np.divide(s - low, span, out=np.zeros_like(s), where=span > 0)


def fuse_rerank_run(rows: np.ndarray, hybrid_scores: np.ndarray, ce_scores: np.ndarray,
                    alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """후보 [Q × K]를 점수 = (1 − α) × 하이브리드 + α × cross-encoder (각각 질의마다 min-max) 내림차순으로 다시 줄 세운
    순위표 (행 번호, 합친 점수).

    α = 1 → cross-encoder만, α = 0 → 하이브리드 순서 그대로. 동점이면 하이브리드 순위가 높은 쪽이 앞
    (후보는 이미 하이브리드 순서이므로 stable 정렬이 그 순서를 지킨다).
    """
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha는 0~1: {alpha}")
    if not rows.shape == hybrid_scores.shape == ce_scores.shape:
        raise ValueError(f"모양이 다름: rows {rows.shape}, hybrid {hybrid_scores.shape}, ce {ce_scores.shape}")
    fused = (1 - alpha) * minmax_rows(hybrid_scores) + alpha * minmax_rows(ce_scores)
    order = np.argsort(-fused, axis=1, kind="stable")
    return np.take_along_axis(rows, order, axis=1), np.take_along_axis(fused, order, axis=1)


def fuse_rerank(rows: np.ndarray, hybrid_scores: np.ndarray, ce_scores: np.ndarray, alpha: float) -> np.ndarray:
    """fuse_rerank_run의 행 번호만."""
    return fuse_rerank_run(rows, hybrid_scores, ce_scores, alpha)[0]


def save_scores(path: Path, rows: np.ndarray, scores: np.ndarray, query_ids: list[str],
                review_scores: np.ndarray | None = None) -> None:
    """점수 파일: rows = 채점한 후보 행 번호 (하이브리드 순서), scores [Q × K], (single) review_scores [Q × K × 5], query_ids."""
    if rows.shape != scores.shape or rows.shape[0] != len(query_ids):
        raise ValueError(f"rows {rows.shape}, scores {scores.shape}, query_ids {len(query_ids)}개: 모양이 맞지 않음")
    if review_scores is not None and review_scores.shape[:2] != rows.shape:
        raise ValueError(f"review_scores {review_scores.shape}의 앞 두 칸이 rows {rows.shape}와 다름")
    arrays = {"rows": rows.astype(np.int32), "scores": scores.astype(np.float32),
              "query_ids": np.asarray(query_ids, dtype=str)}
    if review_scores is not None:
        arrays["review_scores"] = review_scores.astype(np.float32)
    _save_npz(path, **arrays)


def load_scores(path: Path, expected_query_ids: list[str],
                candidate_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """점수 파일 → (scores, review_scores 또는 None).

    query_ids 순서가 다르거나, 채점한 rows가 지금 후보 파일의 상위 K와 다르면 ValueError
    (다른 후보로 만든 점수를 섞는 실수를 막는다).
    """
    with np.load(path) as f:
        if f["query_ids"].tolist() != list(expected_query_ids):
            raise ValueError(f"{path}: query_ids 순서가 기대와 다름")
        rows = f["rows"]
        if candidate_rows.shape[0] != rows.shape[0]:
            raise ValueError(f"{path}: 질의 수 {rows.shape[0]} ≠ 후보 파일 {candidate_rows.shape[0]}")
        k = rows.shape[1]
        if candidate_rows.shape[1] < k or not np.array_equal(rows, candidate_rows[:, :k]):
            raise ValueError(f"{path}: 채점한 후보가 지금 후보 파일의 상위 {k}개와 다름 → 다시 채점")
        return f["scores"], (f["review_scores"] if "review_scores" in f.files else None)
