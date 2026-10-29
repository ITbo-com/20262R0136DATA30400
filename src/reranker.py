"""Cross-encoder 재정렬 (LTR 2): 리뷰와 상품을 한 입력으로 같이 읽고 점수를 낸다.

bi-encoder는 둘을 따로 벡터로 만들어 비교하지만, cross-encoder는 리뷰 단어와 상품 단어가
attention으로 직접 만나므로 더 정확하다. 대신 느려서 후보 50개에만 쓴다.
학습은 그룹(정답 1 + 오답 7) 안에서 softmax cross-entropy를 쓰는 listwise loss.

[문제지] TODO 3곳을 채운다. 확인: python -m pytest tests/test_reranker.py
"""
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.text import query_text
from src.training import train_loop
from src.utils import SEED


class CrossEncoder(torch.nn.Module):
    def __init__(self, name_or_path: str):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=1)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def forward(self, queries: list[str], items: list[str], max_tokens: int) -> torch.Tensor:
        # longest_first: 합이 max_tokens를 넘으면 더 긴 쪽(대개 상품 설명)부터 자른다
        batch = self.tokenizer(queries, items, padding=True, truncation="longest_first", max_length=max_tokens,
                               return_tensors="pt").to(self.device)
        return self.model(**batch).logits.squeeze(-1)

    def save(self, path) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


def listwise_loss(scores: torch.Tensor) -> torch.Tensor:
    """scores [질의 수, 그룹 크기], 각 행의 0번 열이 정답.

    할 일: 그룹 안 softmax의 정답 확률을 높이는 cross-entropy. 정답 위치는 모두 0.
    생각해 볼 것: 쌍마다 '맞다/아니다'를 따로 맞히는 pointwise loss와 무엇이 다른가?
    """
    raise NotImplementedError("TODO: listwise_loss")


def make_groups(queries: list[dict], gold_idx: np.ndarray, cand_idx: np.ndarray, group_size: int, depth: int,
                words_per_review: int | None, min_reviews: int, rng: random.Random) -> list[tuple[str, list[int]]]:
    """질의마다 (증강된 질의 텍스트, [정답, 오답 group_size-1개]). 끝나면 순서를 섞는다.

    할 일 (질의마다):
      - negs = cand_idx[i] 앞 depth개 중 정답이 아닌 것
      - 오답 group_size-1개: 충분하면 rng.sample, 모자라면 rng.choices(중복 허용) → 그룹 크기를 항상 같게
      - 텍스트 = query_text(q["reviews"], words_per_review, rng, min_reviews)
      끝나면 rng.shuffle
    """
    raise NotImplementedError("TODO: make_groups")


def train_reranker(ce: CrossEncoder, item_texts: list[str], queries: list[dict], gold_idx: np.ndarray,
                   cand_idx: np.ndarray, cfg: dict, ckpt_dir: Path) -> None:
    r = cfg["reranker"]
    bq = r["batch_queries"]

    def make_batches(epoch: int):
        g = make_groups(queries, gold_idx, cand_idx, r["group_size"], r["negative_depth"], r["words_per_review"],
                        r["min_reviews"], random.Random(SEED + epoch))
        return [g[i:i + bq] for i in range(0, len(g), bq)]

    def loss_fn(batch):
        q_texts = [text for text, items in batch for _ in items]
        i_texts = [item_texts[j] for _, items in batch for j in items]
        return listwise_loss(ce(q_texts, i_texts, r["max_tokens"]).float().view(len(batch), -1))

    train_loop(ce, make_batches, loss_fn, r["epochs"], math.ceil(len(queries) / bq), r["lr"], r["warmup_ratio"],
               ckpt_dir, r["max_steps"])


@torch.no_grad()
def score_candidates(ce: CrossEncoder, item_texts: list[str], queries: list[dict], cand_idx: np.ndarray,
                     words_per_review: int | None, max_tokens: int, batch_size: int) -> np.ndarray:
    """후보 [n_q, k] 전부의 cross-encoder 점수 [n_q, k] (float32).

    할 일:
      1. ce.eval(), 질의 텍스트는 증강 없이 query_text(q["reviews"], words_per_review)
      2. 모든 (질의 i, 후보 c) 쌍을 batch_size씩 묶어 ce(질의들, 상품 텍스트들, max_tokens)
         (GPU면 torch.autocast fp16)
      3. 결과를 out[i, c] 자리에 넣는다.
    """
    raise NotImplementedError("TODO: score_candidates")
