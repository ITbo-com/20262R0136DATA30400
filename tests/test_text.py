import random

from src.text import item_text, query_text, select_reviews

ITEM = {"item_id": "I1", "title": "Red Mug", "store": "Acme", "features": "", "description": "Holds <b>12</b> oz"}
REVIEWS = [{"text": f"review {i} " + "word " * 10} for i in range(5)]


def test_item_text_title_first_and_skips_empty_fields():
    assert item_text(ITEM) == "Red Mug . Acme . Holds 12 oz"


def test_item_text_title_repeat():
    assert item_text(ITEM, title_repeat=2).startswith("Red Mug . Red Mug . Acme")


def test_query_text_keeps_order_and_truncates_each_review():
    assert query_text(REVIEWS, max_words_per_review=2) == " | ".join(f"review {i}" for i in range(5))


def test_select_reviews_without_rng_returns_all_in_order():
    assert select_reviews(REVIEWS, None) == REVIEWS


def test_query_text_augmentation_is_reproducible_subset():
    a = query_text(REVIEWS, rng=random.Random(0), min_reviews=3)
    assert a == query_text(REVIEWS, rng=random.Random(0), min_reviews=3)
    parts = a.split(" | ")
    assert 3 <= len(parts) <= 5
    assert set(parts) <= {query_text([r]) for r in REVIEWS}
