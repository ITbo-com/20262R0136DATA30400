import json

import numpy as np
import pytest

from scripts.meta_tune import learn_seen_weights, learn_unseen_weights, load_meta_signal, meta_path
from scripts.time_tune import time_path
from src.meta_signal import GUESS_FEATURES, META_NAMES, PAIR_FEATURES, review_meta
from src.time_signal import DATE_FEATURES, GAP_EDGES, YEAR_MS, review_times
from tests.test_time_tune import CATALOG, write_tables


def query(i, rng):
    """짝수 = cassette(2005년쯤, 도움돼요 많음), 홀수 = wireless(2020년쯤, 도움돼요 없음). 상품마다 시기가 조금씩 다르다."""
    old = i % 2 == 0
    years = (2005 if old else 2020) + (i % 7) * 0.3 + rng.uniform(-0.5, 0.5, 5)
    return {"query_id": f"Q{i}", "item_id": f"I{i}",
            "reviews": [{"text": "x" * int(rng.integers(5, 50)), "timestamp": int(y * YEAR_MS), "rating": float(rng.integers(1, 6)),
                         "verified_purchase": bool(rng.integers(0, 2)), "helpful_vote": int(rng.integers(20, 40) if old else 0)}
                        for y in years]}


RNG = np.random.default_rng(0)
TRAIN = [query(i, RNG) for i in range(60)]      # I60~I79는 예전 리뷰가 없는 상품
TEST = [query(i, RNG) for i in range(60)]       # 같은 상품 60개의 다른 리뷰


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.time_tune.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("scripts.meta_tune.OUTPUT_DIR", tmp_path)
    write_tables(time_path(False))
    return tmp_path


def write_weights(seen=DATE_FEATURES + PAIR_FEATURES + 1, unseen=GUESS_FEATURES + 1, names=META_NAMES):
    meta_path(False).write_text(json.dumps({"fields": list(names), "seen_weights": [0.1] * seen, "unseen_weights": [0.1] * unseen}),
                                encoding="utf-8")


def test_load_meta_signal_keeps_past_reviews_and_predicts_the_rest(outputs):
    write_weights()
    made = load_meta_signal(CATALOG, TRAIN, debug=False)
    assert made.time.seen.tolist() == [True] * 60 + [False] * 20
    assert made.item_meta[0, 0, 0] == pytest.approx(np.log1p(TRAIN[0]["reviews"][0]["helpful_vote"]))
    assert (made.guessed[:60] == 0).all()                                    # 본 상품은 실제 값을 쓰므로 예측하지 않는다
    assert made.guessed[60:80:2, 0].min() > made.guessed[61:80:2, 0].max()   # 도움돼요: cassette 쪽이 많다


def test_load_meta_signal_says_what_to_run_when_the_weights_are_missing(outputs):
    with pytest.raises(SystemExit, match="scripts.meta_tune"):
        load_meta_signal(CATALOG, TRAIN, debug=False)


def test_load_meta_signal_stops_when_the_weights_were_made_for_other_fields(outputs):
    write_weights(names=META_NAMES[::-1])
    with pytest.raises(SystemExit):
        load_meta_signal(CATALOG, TRAIN, debug=False)


def test_learned_seen_weights_prefer_the_item_with_similar_reviews(outputs):
    write_weights()
    made = load_meta_signal(CATALOG, TRAIN, debug=False)
    rows = np.tile(np.arange(80), (60, 1))                                   # 모든 상품이 후보
    weights = learn_seen_weights(made, TEST, rows, gold=np.arange(60))
    assert len(weights) == DATE_FEATURES + PAIR_FEATURES + 1
    features = made.seen_features(review_times(TEST[:1]), review_meta(TEST[:1]), np.array([[0, 1]]))[0]
    right, wrong = features @ weights[:-1] + weights[-1]
    assert right > 0 > wrong


def test_learned_unseen_weights_count_only_items_without_reviews_as_wrong():
    cand = np.tile(np.arange(80), (20, 1))
    weights, stats = learn_unseen_weights(CATALOG, TRAIN[:40], TRAIN[40:], cand, gap=np.zeros(len(GAP_EDGES) - 1))
    assert len(weights) == GUESS_FEATURES + 1 and np.isfinite(weights).all()
    assert stats["n_right_unseen"] == 40                                     # 맞는 짝 = trainpart 상품과 자기 리뷰
    assert stats["n_wrong_unseen"] == 20 * 20                                # 틀린 짝 = dev 질의마다 예전 리뷰가 없는 후보 20개
    assert set(stats["dev_correlation"]) == set(META_NAMES)
