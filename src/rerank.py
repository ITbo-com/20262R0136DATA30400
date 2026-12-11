"""cross-encoder 재순위화 (스펙 4·6절): (리뷰, 상품) 입력 만들기 → 점수 → 다시 줄 세우기, 점수 파일.

입력 방식 두 가지:
  joint  (합쳐 읽기)   [CLS] r1 | r2 | r3 | r4 | r5 [SEP] 상품 [SEP]   → 질의-상품 한 쌍에 입력 1개
  single (리뷰 하나씩) [CLS] r_i [SEP] 상품 [SEP] × 리뷰 5개            → 점수 = 5개 logit의 평균
"""
from src.dense import pack_query
from src.text import item_text

LAYOUTS = ("joint", "single")
MAX_LEN = 512          # BERT 위치 임베딩 한도 = 입력 전체 길이
REVIEW_SHARE = 256     # 리뷰 쪽 기본 몫. 내용 자리 509 = 리뷰 256 + 상품 253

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
