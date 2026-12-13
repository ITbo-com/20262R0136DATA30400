import json

import numpy as np
import pytest

from scripts.time_tune import MIN_LEAD, dev_tables, load_signal, past_reviews, sure_pairs, time_path
from src.time_signal import DATE_FEATURES, GAP_EDGES, YEAR_MS, overlap_table

# 낱말로 시기를 알 수 있는 상품 80개: 짝수 = cassette(2005년쯤), 홀수 = wireless(2020년쯤)
CATALOG = [{"item_id": f"I{i}", "title": ("wireless" if i % 2 else "cassette") + " gadget", "store": ""} for i in range(80)]


def query(i, rng):
    years = (2020 if i % 2 else 2005) + rng.uniform(-3, 3, 5)
    return {"query_id": f"Q{i}", "item_id": f"I{i}", "reviews": [{"text": "x", "timestamp": int(y * YEAR_MS)} for y in years]}


RNG = np.random.default_rng(0)
TRAIN = [query(i, RNG) for i in range(60)]      # I60~I79는 예전 리뷰가 없는 상품
IDS = [item["item_id"] for item in CATALOG]


def test_past_reviews_marks_only_train_items():
    rows, times, seen = past_reviews(TRAIN[:2], IDS)
    assert rows.tolist() == [0, 1] and seen.tolist() == [True, True] + [False] * 78
    assert times[1].tolist() == [r["timestamp"] for r in TRAIN[1]["reviews"]]


def test_dev_tables_do_not_count_the_gold_as_a_wrong_candidate():
    trainpart, dev = TRAIN[:30], TRAIN[30:]
    cand = np.tile(np.arange(80), (30, 1))      # 모든 상품이 후보
    tables, stats = dev_tables(CATALOG, trainpart, dev, cand)
    assert len(tables["overlap_table"]) == 26 and len(tables["gap_table"]) == len(GAP_EDGES) - 1
    assert stats["n_wrong_seen"] == 30 * 60 - 30      # 질의마다 본 상품 60개 중 자기 정답 1개를 뺀다 (정답의 리뷰 = 질의 자신)
    assert stats["n_wrong_unseen"] == 30 * 20
    assert stats["dev_mae_years"] < stats["dev_mae_mean_years"]     # 평균으로 찍는 것보다 낫다
    json.dumps(tables)                                # 파일로 쓸 수 있는 값


def write_tables(path, edges=GAP_EDGES):
    path.parent.mkdir(parents=True, exist_ok=True)
    tables = {"overlap_table": overlap_table(np.repeat(np.arange(26), 4)).tolist(), "gap_edges": list(map(float, edges)),
              "gap_table": [0.1] * (len(GAP_EDGES) - 1), "date_weights": [0.5] * (DATE_FEATURES + 1)}
    path.write_text(json.dumps(tables), encoding="utf-8")


def test_load_signal_predicts_only_items_without_reviews(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.time_tune.OUTPUT_DIR", tmp_path)
    write_tables(time_path(False))
    signal = load_signal(CATALOG, TRAIN, debug=False)
    assert signal.seen.tolist() == [True] * 60 + [False] * 20
    assert (signal.release[:60] == 0).all()
    assert (signal.release[61:80:2] > 2015).all() and (signal.release[60:80:2] < 2010).all()


def test_load_signal_stops_when_the_table_was_made_with_other_bins(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.time_tune.OUTPUT_DIR", tmp_path)
    write_tables(time_path(False), edges=GAP_EDGES + 1)
    with pytest.raises(SystemExit):
        load_signal(CATALOG, TRAIN, debug=False)


def test_load_signal_says_what_to_run_when_the_table_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.time_tune.OUTPUT_DIR", tmp_path)
    with pytest.raises(SystemExit, match="scripts.time_tune"):
        load_signal(CATALOG, TRAIN, debug=False)


def test_sure_pairs_need_both_channels_to_agree_and_a_clear_lead():
    ranked = np.array([[7, 1], [7, 1], [7, 1], [7, 1]])                       # 재순위화 1등은 모두 상품 7
    votes = (np.array([[7, 2], [7, 2], [3, 7], [7, 2]]),
             np.array([[MIN_LEAD, 1.0], [MIN_LEAD - 0.1, 1.0], [9.0, 1.0], [0.0, 0.0]]))
    # 질의 1 = 2등과 차이가 작음, 2 = 두 1등이 다름, 3 = 맞는 단어가 없음
    assert sure_pairs(ranked, votes).tolist() == [0]
