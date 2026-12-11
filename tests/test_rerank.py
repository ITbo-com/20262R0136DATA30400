import pytest

from src.rerank import item_tokens, joint_input, pair_inputs, single_inputs, split_budget
from tests.test_dense import StubTokenizer

SPECIAL = (1, 2, 3)   # [CLS], [SEP], 리뷰 구분자 "|"


class TruncStub(StubTokenizer):
    """special token 없이도 max_length에서 자르는 가짜 토크나이저 (앞을 남긴다)."""

    def __call__(self, texts, add_special_tokens=True, truncation=False, max_length=None):
        out = super().__call__(texts, add_special_tokens=add_special_tokens)["input_ids"]
        if truncation and max_length:
            out = [ids[:max_length] for ids in out]
        return {"input_ids": out}


# ---------- 토큰 나누기 (스펙 4-1 예시 표 + 경계) ----------

@pytest.mark.parametrize("review_len, item_len, expected", [
    (120, 600, (120, 389)),   # 합쳐 읽기, 리뷰가 짧음 → 남는 자리를 상품이 씀
    (800, 150, (359, 150)),   # 합쳐 읽기, 상품이 짧음 → 남는 자리를 리뷰가 씀
    (800, 600, (256, 253)),   # 둘 다 김 → 기본 몫
    (60, 600, (60, 449)),     # 리뷰 하나씩, 보통 리뷰
    (400, 600, (256, 253)),   # 리뷰 하나씩, 긴 리뷰
    (400, 100, (400, 100)),   # 리뷰 하나씩, 긴 리뷰 + 짧은 상품
    (256, 253, (256, 253)),   # 경계: 정확히 기본 몫
    (256, 600, (256, 253)),
    (800, 253, (256, 253)),
])
def test_split_budget_matches_spec_table(review_len, item_len, expected):
    assert split_budget(review_len, item_len) == expected


# ---------- 입력 모양 ----------

def test_joint_input_keeps_everything_when_it_fits():
    ids, types = joint_input([[5], [6]], [9, 9], SPECIAL, max_len=16, review_share=6)
    assert ids == [1, 5, 3, 6, 2, 9, 9, 2]          # [CLS] r1 | r2 [SEP] 상품 [SEP]
    assert types == [0, 0, 0, 0, 0, 1, 1, 1]        # 첫 [SEP]까지 0, 상품과 마지막 [SEP]은 1


def test_joint_input_cuts_reviews_by_water_filling_and_item_from_the_end():
    # 내용 자리 13: 리뷰 쪽 12 → 몫 6 (구분자 2 + 리뷰 토큰 4 = [1, 1, 2]), 상품 10 → 7
    ids, types = joint_input([[5] * 4, [6] * 2, [7] * 4], [9] * 10, SPECIAL, max_len=16, review_share=6)
    assert ids == [1, 5, 3, 6, 3, 7, 7, 2] + [9] * 7 + [2]
    assert len(ids) == 16 and types == [0] * 8 + [1] * 8


def test_single_inputs_make_one_input_per_review():
    pairs = single_inputs([[5] * 10, [6]], [9] * 10, SPECIAL, max_len=16, review_share=6)
    assert pairs[0] == ([1] + [5] * 6 + [2] + [9] * 7 + [2], [0] * 8 + [1] * 8)       # 긴 리뷰: 6 / 7
    assert pairs[1] == ([1, 6, 2] + [9] * 10 + [2], [0] * 3 + [1] * 11)                # 짧은 리뷰: 상품을 전부


def test_pair_inputs_dispatches_by_layout():
    reviews, item = [[5], [6], [7]], [9]
    assert pair_inputs("joint", reviews, item, SPECIAL, 16, 6) == [joint_input(reviews, item, SPECIAL, 16, 6)]
    assert pair_inputs("single", reviews, item, SPECIAL, 16, 6) == single_inputs(reviews, item, SPECIAL, 16, 6)
    with pytest.raises(ValueError):
        pair_inputs("max", reviews, item, SPECIAL, 16, 6)


def test_item_tokens_have_no_special_tokens_and_keep_the_front():
    item = {"item_id": "I1", "title": "aa", "store": "b", "features": "ccc dddd"}   # "aa | b | ccc dddd"
    assert item_tokens(TruncStub(), [item], max_len=8) == [[102, 101, 101, 101, 103]]   # 8 − 3 = 5개


def test_inputs_never_exceed_max_len():
    # 리뷰 수·리뷰 길이·상품 길이(빈 것 포함)를 바꿔 가며: 입력 길이 ≤ max_len, ids와 types 길이가 같다
    for layout in ("joint", "single"):
        for n in (1, 5, 7):
            for r in (0, 1, 5, 40):
                for i in (0, 1, 13, 40):
                    for ids, types in pair_inputs(layout, [[5] * r] * n, [9] * i, SPECIAL, 16, 6):
                        assert len(ids) == len(types) <= 16


def test_bad_budget_settings_are_rejected():
    with pytest.raises(ValueError):
        split_budget(10, 10, max_len=16, review_share=14)                 # 몫 14 > 내용 자리 13
    with pytest.raises(ValueError):
        joint_input([], [9], SPECIAL, max_len=16, review_share=6)         # 리뷰 없음
    with pytest.raises(ValueError):
        joint_input([[5]] * 5, [9] * 20, SPECIAL, max_len=16, review_share=2)   # 몫 2 < 구분자 4개
