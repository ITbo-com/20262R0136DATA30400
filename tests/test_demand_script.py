import json

import numpy as np
import pytest

from scripts.demand import kept_share, make_plan, output_name, read_strength, targets
from scripts.demand_tune import strength_path
from scripts.rerank_files import choice_path, predict_metrics_path

SOURCE = {"layout": "single", "K": 100, "alpha": 0.6, "recall@10": 0.7115}


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.demand_tune.OUTPUT_DIR", tmp_path)
    return tmp_path


def write_choice(base, source, strength=0.07):
    path = strength_path(base, False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"source": source, "strength": strength, "gain": 0.019}), encoding="utf-8")


def test_targets_lists_one_file_per_base_and_model():
    assert targets(["hybrid", "rerank"], ["trainpart", "full"]) == [("hybrid", "full"), ("rerank", "trainpart"),
                                                                    ("rerank", "full")]


def test_output_name_follows_the_uncorrected_file():
    assert output_name("hybrid", "full", None, debug=False) == "hybrid_demand"
    assert output_name("rerank", "full", SOURCE, debug=False) == "rerank_single_full_demand"
    assert output_name("rerank", "trainpart", SOURCE, debug=True) == "rerank_single_demand_debug"
    assert output_name("rerank", "trainpart", SOURCE, debug=False, suffix="review") == "rerank_single_review"


def test_read_strength_returns_the_tuned_choice(out):
    write_choice("rerank", SOURCE)
    assert read_strength("rerank", SOURCE, debug=False)["strength"] == 0.07


def test_read_strength_stops_when_the_reranker_setting_changed_after_tuning(out):
    write_choice("rerank", SOURCE)
    with pytest.raises(SystemExit, match="demand_tune"):
        read_strength("rerank", {**SOURCE, "alpha": 0.8}, debug=False)


def test_read_strength_stops_without_tuning(out):
    with pytest.raises(SystemExit, match="demand_tune"):
        read_strength("hybrid", None, debug=False)


def test_kept_share_counts_shared_items_whatever_their_order():
    before = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    after = np.array([[1, 0, 3, 2], [4, 8, 9, 7]])          # 첫 질의는 순서만 다름 → 4/4, 둘째는 2/4
    assert kept_share(before, after) == pytest.approx(0.75)


def test_make_plan_needs_a_finished_test_prediction(out, monkeypatch):
    # 재순위화 test 점수 파일은 예측이 끝났다는 기록(rerank_predict_*.json)이 있을 때만 믿는다
    monkeypatch.setattr("scripts.rerank_files.OUTPUT_DIR", out)
    write_choice("hybrid", None, strength=0.07)
    write_choice("rerank", SOURCE, strength=0.05)
    choice_path(False).write_text(json.dumps({"winner": "single", "layouts": {"single": SOURCE}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="rerank_predict"):
        make_plan(["hybrid", "rerank"], ["trainpart"], debug=False)
    predict_metrics_path("single", "trainpart", False).write_text(json.dumps({"K": 100}), encoding="utf-8")
    plan = make_plan(["hybrid", "rerank"], ["trainpart"], debug=False, suffix="review")
    assert [(base, model, name, choice["strength"]) for base, model, name, choice in plan] == [
        ("hybrid", "full", "hybrid_review", 0.07), ("rerank", "trainpart", "rerank_single_review", 0.05)]


@pytest.mark.parametrize("scored, enough", ((50, False), (100, True), (200, True)))
def test_make_plan_needs_test_scores_as_deep_as_the_chosen_k(out, monkeypatch, scored, enough):
    # 더 깊게 채점한 파일은 앞 K개만 쓰면 된다. 얕은 파일이면 예전 제출 파일을 지우기 전에 멈춰야 한다
    monkeypatch.setattr("scripts.rerank_files.OUTPUT_DIR", out)
    write_choice("rerank", SOURCE)
    choice_path(False).write_text(json.dumps({"winner": "single", "layouts": {"single": SOURCE}}), encoding="utf-8")
    predict_metrics_path("single", "full", False).write_text(json.dumps({"K": scored}), encoding="utf-8")
    if enough:
        assert len(make_plan(["rerank"], ["full"], debug=False)) == 1
    else:
        with pytest.raises(SystemExit, match="rerank_predict"):
            make_plan(["rerank"], ["full"], debug=False)
