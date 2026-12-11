import numpy as np

from scripts.rerank_tune import changed_layouts, check_problems, choose, pick_winner, run2_estimate, tune_table
from src.evaluate import recall_at_k_rows
from src.rerank import fuse_rerank


def row(layout, k, alpha, r10):
    return {"layout": layout, "K": k, "alpha": alpha, "recall@10": r10}


def test_tune_table_alpha_zero_is_the_hybrid_and_alpha_one_is_the_cross_encoder_alone():
    rng = np.random.default_rng(0)
    cand = np.stack([rng.permutation(50)[:12] for _ in range(6)])   # 질의 6개 × 후보 12개
    hyb = -np.sort(-rng.random((6, 12)), axis=1)                    # 하이브리드 점수 (내림차순)
    ce = {"joint": rng.random((6, 12)), "single": rng.random((6, 12))}
    gold = cand[np.arange(6), [0, 3, 9, 10, 11, 5]]                 # 하이브리드 1·4·10·11·12·6등
    table = tune_table(cand, hyb, ce, gold, ks=(10, 12), alphas=(0.0, 1.0))
    assert len(table) == 2 * 2 * 2                                  # 방식 × K × α
    assert all(r["recall@10"] == recall_at_k_rows(cand, gold, 10) for r in table if r["alpha"] == 0.0)
    want = recall_at_k_rows(fuse_rerank(cand[:, :10], hyb[:, :10], ce["single"][:, :10], 1.0), gold, 10)
    assert next(r for r in table if r["layout"] == "single" and r["K"] == 10 and r["alpha"] == 1.0)["recall@10"] == want


def test_choose_takes_the_smallest_k_within_0005_and_the_larger_alpha_on_ties():
    rows = [row("joint", 100, 0.8, 1401 / 2000), row("joint", 100, 0.9, 1401 / 2000), row("joint", 200, 0.7, 1410 / 2000)]
    assert choose(rows) == rows[1]          # K 100은 최고와 9/2000 = 0.0045 차이 → 고름, 동점이면 큰 α


def test_choose_moves_to_a_deeper_k_when_the_gap_reaches_0005():
    rows = [row("joint", 100, 0.9, 1400 / 2000), row("joint", 200, 0.7, 1410 / 2000), row("joint", 300, 1.0, 1412 / 2000)]
    assert choose(rows) == rows[1]          # K 100은 12/2000 차이 → 탈락, K 200은 2/2000 차이 → 고름
    rows2 = [row("joint", 100, 0.9, 1400 / 2000), row("joint", 200, 0.7, 1410 / 2000)]
    assert choose(rows2) == rows2[1]   # 정확히 10/2000 = 0.005 차이 → K 100 탈락


def test_pick_winner_needs_a_0005_gain_for_single():
    joint = row("joint", 100, 1.0, 1400 / 2000)
    assert pick_winner({"joint": joint, "single": row("single", 100, 1.0, 1410 / 2000)}) == "single"   # 정확히 0.005
    assert pick_winner({"joint": joint, "single": row("single", 100, 1.0, 1409 / 2000)}) == "joint"


def test_check_problems_catches_fusion_bugs_and_mixed_files():
    table = [row("joint", 100, 0.0, 0.60), row("joint", 100, 1.0, 0.65), row("joint", 200, 0.0, 0.60),
             row("single", 100, 1.0, 0.66), row("single", 100, 0.0, 0.60)]
    rescored = {"joint": 0.65, "single": 0.66}
    assert check_problems(table, 0.60, rescored) == []
    assert len(check_problems(table, 0.61, rescored)) == 3                          # α = 0 줄 3개 ≠ 하이브리드
    assert len(check_problems(table, 0.60, {**rescored, "single": 0.67})) == 1      # 점수 파일과 기록이 다른 실행


def test_run2_estimate_adds_test_scoring_and_full_training():
    chosen = {"joint": row("joint", 100, 0.7, 0.70), "single": row("single", 200, 0.6, 0.70)}
    common = {"train_minutes": 36.0, "n_train": 18000, "n_dev": 2000, "best_epoch": 1, "config": {"epochs": 2}}
    metrics = {"joint": {**common, "inputs_per_second": 1000.0, "inputs_per_pair": 1},
               "single": {**common, "inputs_per_second": 2000.0, "inputs_per_pair": 5}}
    est = run2_estimate(chosen, metrics, "joint", n_test=36000)
    # joint test 36,000 × 100 ÷ 1,000 = 3,600초 = 1시간 (trainpart·full 모델 각각)
    # full 학습 36분 × 20,000/18,000 × 1/2 = 20분, single test 36,000 × 200 × 5 ÷ 2,000 = 18,000초 = 5시간
    assert est["hours"] == {"winner_test_trainpart": 1.0, "winner_full_train": 0.33, "winner_test_full": 1.0,
                            "loser_test_trainpart": 5.0}
    assert (est["total_hours"], est["total_krw"]) == (7.33, 15583)
    assert (est["skip_loser_hours"], est["skip_loser_krw"]) == (2.33, 4958)
    # single이 이기면: single test 36,000 × 200 × 5 ÷ 2,000 = 18,000초 = 5시간 (trainpart·full 모델 각각)
    # full 학습 0.33시간 (같은 기록), 진 joint test 36,000 × 100 ÷ 1,000 = 1시간 → 합계 5 + 0.33 + 5 + 1 = 11.33시간
    est = run2_estimate(chosen, metrics, "single", n_test=36000)
    assert est["hours"] == {"winner_test_trainpart": 5.0, "winner_full_train": 0.33, "winner_test_full": 5.0,
                            "loser_test_trainpart": 1.0}
    assert est["total_hours"] == 11.33


def test_changed_layouts_only_lists_layouts_whose_k_or_alpha_moved():
    new = {"joint": {"K": 100, "alpha": 0.5}, "single": {"K": 200, "alpha": 1.0}}
    assert changed_layouts(None, new) == ["joint", "single"]
    assert changed_layouts(new, new) == []
    old = {"joint": {"K": 100, "alpha": 0.5}, "single": {"K": 300, "alpha": 1.0}}
    assert changed_layouts(old, new) == ["single"]
    assert changed_layouts({"joint": old["joint"]}, new) == ["single"]
