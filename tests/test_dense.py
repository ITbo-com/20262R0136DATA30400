import torch

from src.dense import mean_pool, pack_query, pad_batch

CLS, SEP, BAR = 1, 2, 3


# ---------- 질의 토큰 만들기 ----------

def test_pack_query_keeps_everything_when_it_fits():
    assert pack_query([[5, 6], [7]], max_len=10, cls_id=CLS, sep_id=SEP, bar_id=BAR) == [1, 5, 6, 3, 7, 2]


def test_pack_query_shares_budget_without_dropping_reviews():
    # 예산 = 12 − 2(CLS, SEP) − 2(구분자) = 8 → 리뷰별 [3, 2, 3]
    ids = pack_query([[5] * 10, [6] * 2, [7] * 10], max_len=12, cls_id=CLS, sep_id=SEP, bar_id=BAR)
    assert ids == [1, 5, 5, 5, 3, 6, 6, 3, 7, 7, 7, 2]


# ---------- 배치·pooling ----------

def test_pad_batch_right_pads_and_masks():
    ids, mask = pad_batch([[1, 2, 3], [4]], pad_id=0)
    assert ids.tolist() == [[1, 2, 3], [4, 0, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_mean_pool_ignores_padding():
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])   # 세 번째 칸은 패딩
    mask = torch.tensor([[1, 1, 0]])
    assert mean_pool(hidden, mask).tolist() == [[2.0, 3.0]]
