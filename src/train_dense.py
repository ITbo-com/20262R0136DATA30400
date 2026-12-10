"""bi-encoder 학습 루프 (pointwise / listwise 공통). 배치 = (질의, 정답 상품) 쌍 B개 → 점수표 [B × B]."""
import math
import random
from dataclasses import dataclass

import numpy as np
import torch

from src.dense import autocast, embed, pack_query, pad_batch
from src.losses import init_bias, listwise_loss, pointwise_loss
from src.utils import SEED

LOSSES = ("pointwise", "listwise")


@dataclass
class TrainConfig:
    loss: str = "listwise"
    epochs: int = 3
    batch_size: int = 64          # 질의당 in-batch 오답 = batch_size − 1
    lr: float = 2e-5
    bias_lr: float = 1e-3         # pointwise 기준점 b 전용 학습률 (2e-5로는 b가 거의 안 움직인다)
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    query_max_len: int = 512
    augment: bool = False         # epoch마다 질의별로 리뷰 min_reviews~전부를 무작위로 골라 순서 섞기
    min_reviews: int = 3


def linear_warmup(step: int, warmup: int, total: int) -> float:
    """학습률 배수: warmup 동안 0 → 1로 선형 증가, 그 뒤 total에서 0이 되도록 선형 감소."""
    if step < warmup:
        return step / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def epoch_queries(review_ids: list[list[list[int]]], special: tuple[int, int, int],
                  cfg: TrainConfig, epoch: int) -> list[list[int]]:
    """이번 epoch의 질의 토큰 목록. 증강이면 질의마다 리뷰 3~5개를 무작위로 골라 섞는다 (시드 42 + epoch → 재현 가능)."""
    rng = random.Random(SEED + epoch)
    out = []
    for reviews in review_ids:
        if cfg.augment:
            k = rng.randint(min(cfg.min_reviews, len(reviews)), len(reviews))
            reviews = rng.sample(reviews, k)    # k개를 무작위로 고르면서 순서도 섞인다
        out.append(pack_query(reviews, cfg.query_max_len, *special))
    return out


def train(model, review_ids: list[list[list[int]]], pos_item_ids: list[list[int]],
          special: tuple[int, int, int], cfg: TrainConfig, device="cpu", pad_id: int = 0,
          on_epoch_end=None) -> dict:
    """review_ids[i]: 질의 i의 리뷰별 토큰 목록, pos_item_ids[i]: 그 정답 상품의 토큰 목록.

    on_epoch_end(epoch, 평균 손실): epoch이 끝날 때마다 호출 (dev 채점·모델 저장용).
    돌려주는 값: {"epoch_losses": epoch별 평균 손실, "bias": pointwise의 마지막 b (listwise면 None)}
    """
    if cfg.loss not in LOSSES:
        raise ValueError(f"loss는 {LOSSES} 중 하나여야 함: {cfg.loss!r}")
    n, bs = len(review_ids), cfg.batch_size
    steps_per_epoch = n // bs                     # 마지막 덜 찬 배치는 버림 → 매 step 오답 수 일정
    total = steps_per_epoch * cfg.epochs
    warmup = math.ceil(total * cfg.warmup_ratio)

    bias = torch.nn.Parameter(torch.zeros((), device=device))
    groups = [{"params": list(model.parameters()), "lr": cfg.lr, "weight_decay": cfg.weight_decay}]
    if cfg.loss == "pointwise":
        groups.append({"params": [bias], "lr": cfg.bias_lr, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: linear_warmup(s, warmup, total))
    generator = torch.Generator().manual_seed(SEED)   # 배치 섞는 순서 고정
    bias_ready = False
    epoch_losses = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        queries = epoch_queries(review_ids, special, cfg, epoch)
        order = torch.randperm(n, generator=generator).tolist()
        losses = []
        for step in range(steps_per_epoch):
            idx = order[step * bs:(step + 1) * bs]
            q_ids, q_mask = pad_batch([queries[i] for i in idx], pad_id)
            d_ids, d_mask = pad_batch([pos_item_ids[i] for i in idx], pad_id)
            with autocast(device):
                q = embed(model, q_ids.to(device), q_mask.to(device))
                d = embed(model, d_ids.to(device), d_mask.to(device))
            scores = q @ d.T                       # [bs × bs], 대각선 = 정답, 나머지 = in-batch 오답
            if cfg.loss == "pointwise":
                if not bias_ready:                 # 첫 배치에서 b를 정답·오답 점수의 가운데로
                    bias.data.fill_(init_bias(scores.detach()))
                    bias_ready = True
                loss = pointwise_loss(scores, bias)
            else:
                loss = listwise_loss(scores)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        epoch_losses.append(float(np.mean(losses)))
        if on_epoch_end is not None:
            on_epoch_end(epoch, epoch_losses[-1])

    return {"epoch_losses": epoch_losses,
            "bias": bias.detach().item() if cfg.loss == "pointwise" else None}
