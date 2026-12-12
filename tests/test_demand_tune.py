import json

import numpy as np
import pytest

from scripts.demand_tune import (check_problems, load_base, load_demand, plateau, rerank_source, split_half,
                                 strength_hits)
from scripts.hybrid_files import candidate_path, run_path
from scripts.rerank_files import KS, choice_path, score_path
from src.demand import item_demand
from src.rerank import save_scores
from src.retrieval import save_run


@pytest.fixture
def out(tmp_path, monkeypatch):
    for module in ("scripts.hybrid_files", "scripts.rerank_files"):
        monkeypatch.setattr(f"{module}.OUTPUT_DIR", tmp_path)
    return tmp_path


def queries(prefix, n):
    return [{"query_id": f"{prefix}{i}"} for i in range(n)]


def test_strength_hits_marks_golds_inside_the_top10_for_each_strength():
    rows = np.arange(12)[None, :]                     # 정답(행 10)은 11등
    scores = np.linspace(1.0, 0.0, 12)[None, :]
    demand = np.ones(12)
    demand[10] = 0.01                                 # 정답만 아무도 안 찾는 상품
    hits = strength_hits((rows, scores), demand, np.array([10]), strengths=(0.0, 0.1))
    assert hits.tolist() == [[False], [True]]


def test_plateau_is_the_unbroken_range_near_the_best_and_its_middle():
    r10s = [1300, 1380, 1391, 1395, 1400, 1398, 1391, 1300]     # 맞힌 수 / 2000: 0.005 = 10건
    assert plateau([r / 2000 for r in r10s]) == (2, 4, 6)
    broken = [1395, 1300, 1400, 1395]                           # 떨어진 구간 너머의 좋은 값(0번)은 넣지 않는다
    assert plateau([r / 2000 for r in broken]) == (2, 2, 3)
    assert plateau([1390 / 2000, 1400 / 2000]) == (1, 1, 1)     # 정확히 0.005 차이는 구간 밖


def test_split_half_measures_the_gain_on_queries_not_used_for_choosing():
    hits = np.zeros((3, 100), dtype=bool)
    hits[1] = True                                    # 세기 1번이 항상 정답 → 어떻게 나눠도 이득 1
    assert split_half(hits, rounds=5) == {"mean": 1.0, "low5": 1.0}


def test_split_half_does_not_reward_noise():
    hits = np.random.default_rng(0).random((20, 2000)) < 0.5     # 세기마다 무작위 → 고른 쪽에서만 좋아 보인다
    assert abs(split_half(hits, rounds=50)["mean"]) < 0.02


def test_check_problems_catches_changed_order_and_mixed_files():
    assert check_problems("hybrid", zero_r10=0.673, base_r10=0.673, recorded=None) == []
    assert len(check_problems("hybrid", zero_r10=0.670, base_r10=0.673, recorded=None)) == 1    # 세기 0인데 달라짐
    assert len(check_problems("rerank", zero_r10=0.700, base_r10=0.700, recorded=0.7115)) == 1  # 기록과 다른 파일


def test_load_demand_lets_trainpart_compete_on_dev_but_not_on_test(out):
    rows, scores = np.array([[0, 1, 2]]), np.array([[3.0, 2.0, 0.0]])
    splits = {"dev": queries("d", 1), "trainpart": queries("t", 2), "test": queries("e", 1)}
    for split, qs in splits.items():
        save_run(run_path("bm25plus", split), np.repeat(rows, len(qs), axis=0), np.repeat(scores, len(qs), axis=0),
                 [q["query_id"] for q in qs])
    one = item_demand([(rows, scores)], n_items=3)
    assert load_demand("dev", splits, n_items=3, debug=False) == pytest.approx(3 * one)   # dev 1건 + trainpart 2건
    assert load_demand("test", splits, n_items=3, debug=False) == pytest.approx(one)


def write_rerank(out, k=100, alpha=1.0):
    """후보 300개(행 0, 1, 2, ...)와, 하이브리드 순서를 거꾸로 뒤집는 cross-encoder 점수."""
    depth, qs = max(KS), queries("d", 2)
    ids = [q["query_id"] for q in qs]
    rows = np.tile(np.arange(depth), (2, 1))
    save_run(candidate_path("dev", False), rows, np.tile(np.linspace(1, 0, depth), (2, 1)), ids)
    save_scores(score_path("single", "trainpart", "dev", False), rows, np.tile(np.arange(depth, dtype=float), (2, 1)), ids)
    layouts = {"joint": {"K": 200, "alpha": 0.5, "recall@10": 0.6}, "single": {"K": k, "alpha": alpha, "recall@10": 0.7}}
    choice_path(False).parent.mkdir(parents=True, exist_ok=True)
    choice_path(False).write_text(json.dumps({"winner": "single", "layouts": layouts}), encoding="utf-8")
    return qs


def test_rerank_source_reads_the_winner(out):
    write_rerank(out)
    assert rerank_source(False) == {"layout": "single", "K": 100, "alpha": 1.0, "recall@10": 0.7}


def test_load_base_rerank_uses_the_chosen_depth_and_mix(out):
    qs = write_rerank(out)
    (rows, scores), source = load_base("rerank", "dev", qs, debug=False)
    assert rows.shape == (2, 100) and rows[0, :3].tolist() == [99, 98, 97]      # 상위 K = 100 안에서만 뒤집힌다
    assert scores[0, 0] == 1.0 and source["K"] == 100


def test_load_base_hybrid_is_the_candidate_file(out):
    qs = write_rerank(out)
    (rows, _), source = load_base("hybrid", "dev", qs, debug=False)
    assert rows[0].tolist() == list(range(100)) and source is None
