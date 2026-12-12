import numpy as np
import pytest

from scripts.review_dev import SEEN_SHARE, check_problems, mix, simulate, split_reviews
from scripts.make_runs import fit_bm25

VARIANT = {"title_repeat": 1, "k1": 3.0, "b": 1.0}


def query(qid, item, words):
    return {"query_id": qid, "item_id": item, "reviews": [{"text": w} for w in words]}


def test_split_reviews_never_shares_a_review_between_the_two_sides():
    words = ["ant", "bee", "cat", "dog", "eel"]
    asked, known = split_reviews([query("Q", "A", words)] * 20, seed=0)
    for a, k in zip(asked, known):
        assert len(a.split(" | ")) == 3 and len(k.split(" | ")) == 2
        assert sorted(a.split(" | ") + k.split(" | ")) == words
    assert len(set(asked)) > 1                                             # 질의마다 다르게 나뉜다
    assert split_reviews([query("Q", "A", words)] * 20, seed=0) == (asked, known)   # 같은 시드면 같은 나누기


def test_split_reviews_needs_a_review_left_to_attach():
    with pytest.raises(ValueError):
        split_reviews([query("Q", "A", ["ant", "bee", "cat"])], seed=0)


def test_mix_weighs_seen_and_unseen_items():
    assert mix(np.array([1.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])) == pytest.approx([1.0, SEEN_SHARE, 0.0])


def test_simulate_gives_the_gold_its_reviews_only_in_the_seen_world():
    # 정답 B의 설명에는 "wobble"이 없고 리뷰 5개에는 모두 있다
    catalog = [{"item_id": "A", "title": "red mug"}, {"item_id": "B", "title": "blue mug"},
               {"item_id": "C", "title": "green cup"}]
    trainpart, dev = [query("T", "C", ["spill"] * 5)], [query("D", "B", ["wobble"] * 5)]
    plain, seen, unseen = simulate(VARIANT, catalog, trainpart, dev, fit_bm25(VARIANT, catalog), seed=0, depth=3)
    assert plain[1].max() == 0 and unseen[1].max() == 0
    assert seen[0][0, 0] == 1 and seen[1][0, 0] > 0


def test_check_problems_compares_with_the_recorded_scores():
    assert check_problems("rerank", 0.7195, 0.7195, same_plain=True) == []
    assert len(check_problems("rerank", 0.7190, 0.7195, same_plain=False)) == 2
