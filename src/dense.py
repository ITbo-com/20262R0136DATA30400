"""Bi-encoder: 리뷰와 상품을 각각 벡터로 바꾸고(mean pooling), 벡터 내적이 큰 상품을 찾는다.

[문제지] TODO 3곳을 채운다. 확인: python -m pytest tests/test_dense.py
"""
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """padding을 뺀 실제 토큰 벡터들의 평균 = 문장 벡터. last_hidden [B, L, H], attention_mask [B, L] → [B, H]

    할 일: mask를 [B, L, 1]로 늘려 곱한 뒤 L 방향으로 더하고, 실제 토큰 수(mask 합)로 나눈다.
    힌트: 0으로 나누지 않게 .clamp(min=1e-9). mask의 dtype을 last_hidden과 맞춘다.
    """
    raise NotImplementedError("TODO: mean_pool")


class Encoder(torch.nn.Module):
    """질의와 상품을 같은 모델로 인코딩한다 (siamese bi-encoder)."""

    def __init__(self, name_or_path: str):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModel.from_pretrained(name_or_path)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def forward(self, texts: list[str], max_tokens: int) -> torch.Tensor:
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=max_tokens,
                               return_tensors="pt").to(self.device)
        return mean_pool(self.model(**batch).last_hidden_state, batch["attention_mask"])

    def save(self, path) -> None:
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


@torch.no_grad()
def encode(encoder: Encoder, texts: list[str], max_tokens: int, batch_size: int,
           normalize: bool = False) -> np.ndarray:
    """텍스트 목록 → [n, H] float32 벡터 (입력 순서 그대로).

    할 일:
      1. encoder.eval()
      2. 길이 긴 순으로 정렬한 순서 order를 만든다 (np.argsort([-len(t) for t in texts], kind="stable")).
      3. order를 batch_size씩 잘라 encoder(배치 텍스트, max_tokens)로 벡터를 구한다.
         GPU면 torch.autocast(device.type, dtype=torch.float16)으로 감싸 빠르게, 결과는 .float()로.
      4. normalize면 F.normalize(emb, dim=-1)
      5. out[배치 위치] = emb.cpu().numpy()  → 원래 순서 자리에 넣는다.
    생각해 볼 것: 왜 길이순으로 묶으면 빨라지는가? (padding)
    """
    raise NotImplementedError("TODO: encode")


@torch.no_grad()
def search(q_emb: np.ndarray, i_emb: np.ndarray, mask: np.ndarray | None, k: int,
           chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """내적 점수 상위 k개 (위치 [n_q, k], 점수 [n_q, k]). mask=False인 상품은 제외.

    할 일: 상품 벡터를 get_device()로 올리고, 질의를 chunk개씩 (질의 @ 상품.T) → mask=False 칸을 -inf
          (masked_fill(~mask, float("-inf"))) → torch.topk(k) → numpy로 모아 np.vstack.
    """
    raise NotImplementedError("TODO: search")
