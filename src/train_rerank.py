"""cross-encoder 학습 루프 (스펙 5절).

step = 질의 4개 × 그룹 16 (0번 칸 = 정답 1, 나머지 = 하이브리드 후보 상위 200에서 고르게 뽑은 오답 15) → 점수표 [4 × 16]
→ 그룹 listwise 손실. single이면 상품 점수 = 리뷰 5개 입력 logit의 평균 (질의 단위로 학습, 리뷰별 라벨 없음).
"""
import math
from dataclasses import dataclass

import numpy as np
import torch

from src.losses import group_listwise_loss
from src.rerank import LAYOUTS, MAX_LEN, REVIEW_SHARE, pad_pairs, pair_inputs, pair_logits
from src.train_dense import linear_warmup
from src.utils import SEED


@dataclass
class RerankConfig:
    layout: str = "joint"
    epochs: int = 2
    queries_per_step: int = 4
    group_size: int = 16          # 정답 1 + 오답 15
    neg_depth: int = 200          # 오답을 뽑을 후보 범위 (하이브리드 상위 200)
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    max_len: int = MAX_LEN
    review_share: int = REVIEW_SHARE


def sample_negatives(cand_row: np.ndarray, gold: int, n: int, depth: int, rng: np.random.Generator) -> np.ndarray:
    """후보 상위 depth개에서 정답을 빼고 중복 없이 고르게 n개 (catalog 행 번호)."""
    pool = cand_row[:depth]
    pool = pool[pool != gold]
    if len(pool) < n:
        raise ValueError(f"오답 후보 {len(pool)}개 < 필요한 {n}개 (후보 깊이 확인)")
    return rng.choice(pool, size=n, replace=False)


def epoch_negatives(cand_rows: np.ndarray, gold: np.ndarray, cfg: RerankConfig, epoch: int) -> np.ndarray:
    """이번 epoch의 질의별 오답 [질의 수 × (그룹 − 1)]. 난수 = 시드 42 + epoch → 재현 가능, epoch마다 새로 뽑힌다."""
    rng = np.random.default_rng(SEED + epoch)
    return np.stack([sample_negatives(row, g, cfg.group_size - 1, cfg.neg_depth, rng)
                     for row, g in zip(cand_rows, gold)])


def check_groups(groups: np.ndarray) -> None:
    """그룹 [질의 × G] (0번 칸 = 정답). 정답이 오답 칸에도 있으면 같은 상품을 맞다·틀리다 동시에 가르치게 된다 → 멈춤."""
    if (groups[:, 1:] == groups[:, :1]).any():
        raise RuntimeError("정답 상품이 오답 칸에 들어감 (sample_negatives 확인)")


def train(model, review_ids: list[list[list[int]]], gold: np.ndarray, cand_rows: np.ndarray,
          items: list[list[int]], special: tuple[int, int, int], cfg: RerankConfig, device="cpu",
          pad_id: int = 0, on_epoch_end=None) -> dict:
    """review_ids[i]: 질의 i의 리뷰별 토큰, gold[i]: 정답 catalog 행 번호, cand_rows[i]: 하이브리드 후보 행 번호 (1등부터),
    items[행 번호]: 상품 토큰 (special token 없이).

    on_epoch_end(epoch, 평균 손실): epoch이 끝날 때마다 호출 (dev 채점·모델 저장용).
    돌려주는 값: {"epoch_losses": epoch별 평균 손실}
    """
    if cfg.layout not in LAYOUTS:
        raise ValueError(f"layout은 {LAYOUTS} 중 하나: {cfg.layout!r}")
    if cfg.layout == "single" and len({len(r) for r in review_ids}) != 1:
        raise ValueError(f"single: 질의마다 리뷰 수가 같아야 함 (점수표 모양): {sorted({len(r) for r in review_ids})}")
    n, qs = len(review_ids), cfg.queries_per_step
    steps_per_epoch = n // qs                     # 마지막 덜 찬 묶음은 버림 → 매 step 점수표 모양 일정
    if steps_per_epoch == 0:
        raise ValueError(f"질의 {n}개 < 한 step의 질의 {qs}개 → 학습할 step이 없음")
    total = steps_per_epoch * cfg.epochs
    warmup = math.ceil(total * cfg.warmup_ratio)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: linear_warmup(s, warmup, total))
    generator = torch.Generator().manual_seed(SEED)   # 질의 섞는 순서 고정
    epoch_losses = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        negs = epoch_negatives(cand_rows, gold, cfg, epoch)
        order = torch.randperm(n, generator=generator).tolist()
        losses = []
        for step in range(steps_per_epoch):
            idx = order[step * qs:(step + 1) * qs]
            groups = np.concatenate([gold[idx][:, None], negs[idx]], axis=1)    # [qs × G], 0번 칸 = 정답
            check_groups(groups)
            pairs = [x for q, group in zip(idx, groups) for row in group
                     for x in pair_inputs(cfg.layout, review_ids[q], items[row], special, cfg.max_len, cfg.review_share)]
            ids, types, mask = pad_pairs(pairs, pad_id)
            logits = pair_logits(model, ids.to(device), types.to(device), mask.to(device), device)
            scores = logits.view(len(idx), cfg.group_size, -1).mean(dim=2)       # single: 리뷰 점수 평균
            loss = group_listwise_loss(scores)
            value = loss.item()                                                 # GPU 동기화는 step마다 한 번만
            if not math.isfinite(value):                                        # 발산 → 몇 시간 GPU를 버리기 전에 멈춘다
                raise RuntimeError(f"손실이 NaN/inf (epoch {epoch}, step {step + 1}/{steps_per_epoch}) → 학습 발산")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            losses.append(value)
        epoch_losses.append(float(np.mean(losses)))
        if on_epoch_end is not None:
            on_epoch_end(epoch, epoch_losses[-1])

    return {"epoch_losses": epoch_losses}
