"""상품과 질의를 검색 모델이 읽을 문자열로 바꾸기."""
from src.data import clean_text

# 상품 필드 순서: 짧고 정보 밀도가 높은 것부터.
# 256토큰 기준으로 features를 store 앞에 두면 store가 31.7% 상품에서 통째로 잘렸다 → store를 두 번째로.
ITEM_FIELDS = ("title", "store", "features", "description")
SEP = " | "  # 필드·리뷰 사이 구분자 (모델이 경계를 알아보게)


def item_text(item: dict, title_repeat: int = 1) -> str:
    """상품 메타데이터 → 한 문자열. 비어 있거나 없는 필드는 건너뛴다.

    title_repeat: 제목을 몇 번 넣을지. BM25 강화용 (제목 단어의 tf를 키워 제목 쪽으로 기울인다).
    기본값 1 → Dense 입력과 기본 BM25는 그대로.
    """
    title, *rest = (clean_text(item.get(name) or "") for name in ITEM_FIELDS)
    fields = [title] * title_repeat + rest
    return SEP.join(text for text in fields if text)


def review_texts(query: dict) -> list[str]:
    """질의의 리뷰 5개를 원래 순서 그대로 정제해서 돌려준다."""
    return [clean_text(review["text"]) for review in query["reviews"]]


def query_text(query: dict) -> str:
    """리뷰를 전부 이어 붙인 질의 문자열 (BM25용: 길이 제한 없음)."""
    return SEP.join(review_texts(query))


def allocate_budget(lengths: list[int], budget: int) -> list[int]:
    """리뷰별 길이 → 리뷰별로 남길 길이 (예산 재분배, water-filling).

    짧은 리뷰부터 "남은 예산 ÷ 남은 리뷰 수"(공평한 몫)를 준다.
    몫보다 짧은 리뷰는 전부 쓰고, 안 쓴 몫은 뒤의 긴 리뷰들이 나눠 갖는다.
    → 예산을 남김없이 쓰면서도 리뷰가 통째로 사라지지 않는다.
    """
    alloc = [0] * len(lengths)
    left = budget
    shortest_first = sorted(range(len(lengths)), key=lambda i: lengths[i])
    for rank, i in enumerate(shortest_first):
        fair_share = left // (len(lengths) - rank)
        alloc[i] = min(lengths[i], fair_share)
        left -= alloc[i]
    return alloc
