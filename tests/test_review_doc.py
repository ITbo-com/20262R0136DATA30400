import numpy as np
import pytest

from src.demand import apply_demand
from src.review_doc import WEIGHT, attach_reviews, review_gain, review_votes

# 손 계산 예시: 후보 Y(0, train에 없음), Z(1, 리뷰가 안 맞음), X(2, 리뷰가 맞음 = 정답). 행 3, 4는 점수를 0~1로 펴는 양 끝
CAND = np.array([[0, 1, 2]])
BASE = np.array([[1.00, 0.80, 0.75]])
PLAIN = (np.array([[3, 0, 1, 2, 4]]), np.array([[10.0, 9.0, 8.0, 6.0, 0.0]]))          # Y 0.90, Z 0.80, X 0.60
ATTACHED = (np.array([[3, 2, 0, 1, 4]]), np.array([[20.0, 19.0, 17.6, 14.0, 0.0]]))    # X 0.95, Y 0.88, Z 0.70


def test_attach_reviews_changes_only_the_given_items():
    docs = ["steel bowl", "umbrella", ""]
    assert attach_reviews(docs, np.array([2, 0]), ["great cup", "does not slide"]) == [
        "steel bowl | does not slide", "umbrella", "great cup"]
    assert docs == ["steel bowl", "umbrella", ""]          # 원래 목록은 그대로


@pytest.mark.parametrize("rows, reviews", [([0, 0], ["a", "b"]),     # 같은 상품에 두 번
                                           ([0, 1], ["a"])])         # 개수가 다름
def test_attach_reviews_rejects_bad_input(rows, reviews):
    with pytest.raises(ValueError):
        attach_reviews(["x", "y"], rows, reviews)


def test_review_gain_is_the_rise_of_the_scaled_score():
    assert review_gain(PLAIN, ATTACHED, CAND, n_items=5)[0] == pytest.approx([-0.02, -0.10, 0.35])


def test_review_gain_counts_items_outside_a_run_as_zero():
    # 상품 2가 "설명만" 순위표에는 없음 → 0에서 0.95로 오른 것
    plain = (np.array([[3, 0, 1, 4]]), np.array([[10.0, 9.0, 8.0, 0.0]]))
    assert review_gain(plain, ATTACHED, CAND, n_items=5)[0, 2] == pytest.approx(0.95)


def test_review_gain_gives_the_same_answer_in_batches():
    three = [tuple(np.repeat(part, 3, axis=0) for part in run) for run in (PLAIN, ATTACHED)]
    cand = np.array([[0, 1, 2], [2, 1, 0], [1, 2, 0]])
    assert (review_gain(*three, cand, 5, batch_size=2) == review_gain(*three, cand, 5)).all()


def test_review_gain_rejects_runs_of_different_queries():
    with pytest.raises(ValueError):
        review_gain(PLAIN, ATTACHED, np.array([[0, 1, 2]] * 2), n_items=5)


def test_gain_lifts_the_gold_to_the_top():
    gain = review_gain(PLAIN, ATTACHED, CAND, n_items=5)
    base = np.array([[1.00, 0.80, 0.75, 0.0]])                                # 꼴찌 0 → 0~1로 맞춰도 점수가 그대로
    rows, scores = apply_demand(np.array([[0, 1, 2, 4]]), base, np.ones(5), strength=0.07,   # 인기 1 → 보정 0
                                bonus=WEIGHT * np.c_[gain, [0.0]])
    assert rows[0].tolist() == [2, 0, 1, 4]
    assert scores[0] == pytest.approx([1.03, 0.984, 0.72, 0.0])


# 예전 리뷰끼리만 비교한 순위표: 상품 2가 1등(1.0), 3이 0.6, 1이 꼴찌(0). 상품 0은 목록에 없다
VOTES = (np.array([[2, 3, 1]]), np.array([[10.0, 6.0, 0.0]]))


def test_review_votes_share_one_point_mostly_to_the_best_match():
    # softmax(점수 / 0.2): e^5 = 148.41, e^3 = 20.09, e^0 = 1 → 합 169.50
    assert review_votes(VOTES, CAND, n_items=5)[0] == pytest.approx([0.0, 1 / 169.50, 148.41 / 169.50], abs=1e-4)
    assert review_votes(VOTES, np.array([[0, 1, 2, 3, 4]]), n_items=5).sum() == pytest.approx(1.0)


def test_review_votes_are_zero_when_no_word_matches():
    # 점수가 모두 같으면 순서가 행 번호 순일 뿐이라 아무에게도 주지 않는다
    assert review_votes((VOTES[0], np.zeros((1, 3))), CAND, n_items=5).tolist() == [[0.0, 0.0, 0.0]]


def test_review_votes_give_the_same_answer_in_batches():
    three = tuple(np.repeat(part, 3, axis=0) for part in VOTES)
    cand = np.array([[0, 1, 2], [2, 1, 0], [1, 2, 0]])
    assert (review_votes(three, cand, 5, batch_size=2) == review_votes(three, cand, 5)).all()


def test_review_votes_reject_runs_of_different_queries():
    with pytest.raises(ValueError):
        review_votes(VOTES, np.array([[0, 1, 2]] * 2), n_items=5)
