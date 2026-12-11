"""Learning-to-rank 손실 (강의 Search 2-1). 입력은 점수표 S [B × B]: 행 = 질의, 열 = 상품, 대각선 = 정답, 나머지 = in-batch 오답."""
import torch
import torch.nn.functional as F


def listwise_loss(scores: torch.Tensor) -> torch.Tensor:
    """list-wise (binary): 행마다 softmax → 정답(대각선) 칸의 −log 확률 평균 (B지선다 객관식)."""
    labels = torch.arange(scores.shape[0], device=scores.device)
    return F.cross_entropy(scores, labels)


def pointwise_loss(scores: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """point-wise: 칸마다 독립 이진 분류. σ(점수 − b)가 정답 칸은 1, 오답 칸은 0이 되도록 BCE.

    한 행에 정답 1칸 : 오답 B−1칸 → 정답 칸에 가중치 B−1을 줘서 균형을 맞춘다.
    """
    n = scores.shape[0]
    targets = torch.eye(n, device=scores.device, dtype=scores.dtype)
    pos_weight = torch.tensor(n - 1, device=scores.device, dtype=scores.dtype)
    return F.binary_cross_entropy_with_logits(scores - bias, targets, pos_weight=pos_weight)


def init_bias(scores: torch.Tensor) -> float:
    """pointwise 기준점 b의 시작값 = (정답 칸 평균 + 오답 칸 평균) / 2."""
    n = scores.shape[0]
    diag_sum = scores.diagonal().sum()
    pos_mean = diag_sum / n
    neg_mean = (scores.sum() - diag_sum) / (n * n - n)
    return float((pos_mean + neg_mean) / 2)


def group_listwise_loss(scores: torch.Tensor) -> torch.Tensor:
    """재순위화용 list-wise: 점수표 [질의 × 그룹], 행마다 0번 칸 = 정답, 나머지 = 후보에서 고른 오답.

    행마다 softmax → 정답 칸의 −log 확률 평균 (G지선다 객관식). listwise_loss와 같은 식이고 정답 칸 위치만 다르다.
    """
    labels = torch.zeros(scores.shape[0], dtype=torch.long, device=scores.device)
    return F.cross_entropy(scores, labels)
