"""Bi-encoder fine-tuning (LTR 1): InfoNCE (in-batch + BM25 hard negative) + 리뷰 무작위 선택 증강.

[문제지] TODO 3곳을 채운다. 확인: python -m pytest tests/test_biencoder_train.py
학습 루프(optimizer, AMP, 체크포인트)는 src/training.py에 완성되어 있다.
"""
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.dense import Encoder
from src.text import query_text
from src.training import train_loop
from src.utils import SEED


def info_nce_loss(q: torch.Tensor, d: torch.Tensor, temperature: float,
                  d_item_idx: torch.Tensor | None = None) -> torch.Tensor:
    """q [B,H] 질의, d [N,H] 상품(앞 B개가 각 질의의 정답). cosine/τ를 logit으로 정답 칸을 맞히는 cross-entropy.

    할 일:
      1. logits = normalize(q) @ normalize(d).T / temperature        → [B, N]
      2. d_item_idx가 있으면: 질의 i의 정답 상품(d_item_idx[i])과 같은 상품이 다른 칸에도 있으면 그 칸을 -inf로.
         (dup = d_item_idx[None, :] == d_item_idx[:B, None], 대각선(정답 칸)은 False로 되돌린다)
      3. F.cross_entropy(logits, 정답 위치 = torch.arange(B))
    생각해 볼 것: 배치의 다른 상품들이 왜 '공짜 오답'이 되는가? temperature를 1로 하면 어떻게 되는가?
    """
    raise NotImplementedError("TODO: info_nce_loss")


def make_epoch_examples(queries: list[dict], gold_idx: np.ndarray, neg_idx: np.ndarray, depth: int,
                        words_per_review: int | None, min_reviews: int,
                        rng: random.Random) -> list[tuple[str, int, int]]:
    """질의마다 (증강된 질의 텍스트, 정답 위치, hard negative 위치). 마지막에 순서를 섞는다.

    할 일 (질의마다):
      - negs = neg_idx[i]의 앞 depth개 중 정답이 아닌 것 (int로 변환)
      - 텍스트 = query_text(q["reviews"], words_per_review, rng, min_reviews)   ← rng를 넘겨야 증강이 된다
      - (텍스트, int(gold), rng.choice(negs))
      끝나면 rng.shuffle(examples)
    """
    raise NotImplementedError("TODO: make_epoch_examples")


def train_biencoder(encoder: Encoder, item_texts: list[str], queries: list[dict], gold_idx: np.ndarray,
                    neg_idx: np.ndarray, cfg: dict, ckpt_dir: Path) -> None:
    f, d = cfg["finetune"], cfg["dense"]
    if f["grad_checkpointing"]:
        encoder.model.gradient_checkpointing_enable()  # 메모리 절약 (속도는 약간 느려짐)
    bs = f["batch_size"]

    def make_batches(epoch: int):
        rng = random.Random(SEED + epoch)  # epoch마다 다른 증강, 다시 실행해도 같은 결과
        ex = make_epoch_examples(queries, gold_idx, neg_idx, f["hard_negative_depth"], d["words_per_review"],
                                 f["min_reviews"], rng)
        return [ex[i:i + bs] for i in range(0, len(ex), bs)]

    def loss_fn(batch):
        """batch = [(질의 텍스트, 정답 위치, 오답 위치), ...] → 스칼라 loss.

        할 일:
          1. 상품 위치 목록 d_idx = 정답들 + 오답들 (앞 B개가 정답이어야 info_nce_loss와 맞는다)
          2. q = encoder(질의 텍스트들, d["query_max_tokens"]),
             docs = encoder([item_texts[j] for j in d_idx], d["item_max_tokens"])
          3. info_nce_loss(q.float(), docs.float(), f["temperature"], torch.tensor(d_idx, device=q.device))
        """
        raise NotImplementedError("TODO: train_biencoder.loss_fn")

    train_loop(encoder, make_batches, loss_fn, f["epochs"], math.ceil(len(queries) / bs), f["lr"],
               f["warmup_ratio"], ckpt_dir, f["max_steps"])
    if f["grad_checkpointing"]:
        encoder.model.gradient_checkpointing_disable()
