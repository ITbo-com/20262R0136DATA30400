"""상품 메타데이터와 리뷰 5개를 모델 입력 문자열로 바꾼다.

[문제지] TODO 함수 3개를 채운다. 확인: python -m pytest tests/test_text.py
"""
import random

from src.data import clean_text

ITEM_FIELDS = ("title", "store", "features", "description")


def item_text(item: dict, title_repeat: int = 1) -> str:
    """상품 dict → 한 줄 텍스트.

    할 일:
      1. title을 title_repeat번 넣고, 그 뒤에 store, features, description을 둔다 (모두 clean_text 적용).
      2. 빈 문자열은 빼고 " . "로 잇는다.
    힌트:
      - item.get(field) or "" 로 None을 빈 문자열로 바꾼다.
      - title을 맨 앞에 두는 이유: 모델 입력 길이 제한으로 뒤가 잘려도 제목은 남는다.
    예: {"title": "Red Mug", "store": "Acme", "features": "", "description": "Holds 12 oz"}
        → "Red Mug . Acme . Holds 12 oz"
    """
    raise NotImplementedError("TODO: item_text")


def truncate_words(text: str, max_words: int | None) -> str:
    return text if max_words is None else " ".join(text.split()[:max_words])


def select_reviews(reviews: list[dict], rng: random.Random | None, min_reviews: int = 3) -> list[dict]:
    """학습용 증강: 리뷰 일부를 무작위로 고르고 순서를 섞는다.

    할 일:
      - rng가 None이면 list(reviews)를 그대로 돌려준다 (추론 때).
      - 아니면 개수 n을 rng.randint(min(min_reviews, len(reviews)), len(reviews))로 고르고
        rng.sample(reviews, n)을 돌려준다 (sample은 고르면서 순서도 섞는다).
    힌트: random 모듈 함수가 아니라 rng의 메서드를 써야 같은 시드에서 같은 결과가 나온다.
    """
    raise NotImplementedError("TODO: select_reviews")


def query_text(reviews: list[dict], max_words_per_review: int | None = None,
               rng: random.Random | None = None, min_reviews: int = 3) -> str:
    """리뷰 목록 → 질의 텍스트.

    할 일: select_reviews로 고른 리뷰마다 clean_text(r["text"]) → truncate_words(..., max_words_per_review),
          빈 것은 빼고 " | "로 잇는다.
    생각해 볼 것: 리뷰마다 자르지 않고 다 붙인 뒤 512토큰에서 자르면 어떤 리뷰가 사라지는가?
    """
    raise NotImplementedError("TODO: query_text")
