import json

import numpy as np
import pytest

from scripts.demand import kept_share, output_name, read_strength, targets
from scripts.demand_tune import strength_path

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
