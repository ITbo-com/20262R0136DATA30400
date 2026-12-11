from src.text import ITEM_FIELDS, allocate_budget, item_text, query_text, review_texts


# ---------- 상품 텍스트 ----------

def test_item_fields_order_is_title_store_features_description():
    # 짧고 정보 밀도가 높은 필드가 앞 (길이 제한에 걸려도 앞쪽은 살아남음)
    assert ITEM_FIELDS == ("title", "store", "features", "description")


def test_item_text_joins_fields_in_order():
    item = {"item_id": "I1", "title": "Mug", "store": "Acme", "features": "Ceramic", "description": "Big mug"}
    assert item_text(item) == "Mug | Acme | Ceramic | Big mug"


def test_item_text_skips_empty_and_missing_fields():
    # description은 39.7%가 비어 있다 → 빈 칸은 구분자도 남기지 않는다
    item = {"item_id": "I1", "title": "Mug", "store": "", "features": "Ceramic", "description": None}
    assert item_text(item) == "Mug | Ceramic"


def test_item_text_cleans_html():
    item = {"item_id": "I1", "title": "Mug<br />Set", "store": "A &amp; B", "features": "", "description": ""}
    assert item_text(item) == "Mug Set | A & B"


def test_item_text_can_repeat_title():
    # 강화 BM25: 제목 단어의 tf를 3배로 → 제목 쪽으로 기울인다
    item = {"item_id": "I1", "title": "Mug", "store": "Acme", "features": "Ceramic", "description": "Big mug"}
    assert item_text(item, title_repeat=3) == "Mug | Mug | Mug | Acme | Ceramic | Big mug"


def test_item_text_repeat_skips_empty_title():
    item = {"item_id": "I1", "title": "", "store": "Acme", "features": "", "description": None}
    assert item_text(item, title_repeat=3) == "Acme"


# ---------- 질의(리뷰) 텍스트 ----------

def test_review_texts_keeps_original_order_and_cleans():
    query = {"reviews": [{"text": "first<br />one"}, {"text": "second"}]}
    assert review_texts(query) == ["first one", "second"]


def test_query_text_joins_all_reviews():
    query = {"reviews": [{"text": "a"}, {"text": "b"}, {"text": "c"}]}
    assert query_text(query) == "a | b | c"


# ---------- 길이 예산 재분배 ----------

def test_allocate_budget_keeps_everything_when_it_fits():
    assert allocate_budget([10, 20, 30], budget=100) == [10, 20, 30]


def test_allocate_budget_gives_leftover_to_long_reviews():
    # 공평한 몫 100 → 짧은 20·40·60은 전부, 남은 380을 긴 두 개가 190씩
    assert allocate_budget([20, 40, 60, 300, 400], budget=500) == [20, 40, 60, 190, 190]


def test_allocate_budget_keeps_input_positions():
    # 긴 리뷰가 앞에 있어도 결과는 원래 자리 순서대로
    assert allocate_budget([400, 20], budget=100) == [80, 20]


def test_allocate_budget_uses_whole_budget_without_exceeding_lengths():
    lengths = [5, 700, 33, 120, 999]
    alloc = allocate_budget(lengths, budget=321)
    assert sum(alloc) == 321                              # 넘칠 때는 예산을 남김없이 쓴다
    assert all(0 <= a <= n for a, n in zip(alloc, lengths))  # 원래 길이보다 많이 줄 수는 없다
