import numpy as np

from scripts.hybrid_tune import (endpoint_mismatches, final_choice, grid, keep_review_idf, pick, review_idf_gain,
                                 score_setting)


def row(bm25, method, r10, r100, k=60, alpha=0.5):
    return {"bm25": bm25, "method": method, "k": k, "alpha": alpha, "recall@10": r10, "recall@100": r100}


def test_grid_has_297_settings_in_table_order():
    settings = grid()
    assert len(settings) == 297                                   # 3 × (8 × 11 + 11)
    assert settings[0] == {"bm25": "bm25", "method": "rrf", "k": 1, "alpha": 0.0}
    assert settings[88] == {"bm25": "bm25", "method": "cc", "k": None, "alpha": 0.0}
    assert settings[-1] == {"bm25": "bm25plus", "method": "cc", "k": None, "alpha": 1.0}


def test_pick_breaks_ties_by_other_metric_then_table_order():
    table = [row("bm25plus", "rrf", 0.60, 0.92, k=1), row("bm25plus", "rrf", 0.60, 0.93, k=5),
             row("bm25plus", "cc", 0.60, 0.93, k=None)]
    assert pick(table, "recall@10", "recall@100")["k"] == 5      # R@10 동점 → R@100 높은 줄 중 먼저 나온 줄


def test_review_idf_kept_only_with_enough_gain():
    # R@k는 1/2000 단위. 813/2000 − 803/2000은 부동소수로 0.004999…지만 0.005로 본다
    base = [row("bm25_title3", "rrf", 803 / 2000, 0.93)]
    assert keep_review_idf(review_idf_gain(base + [row("bm25plus", "cc", 813 / 2000, 0.93)]))
    assert not keep_review_idf(review_idf_gain(base + [row("bm25plus", "cc", 812 / 2000, 0.93)]))
    assert keep_review_idf(review_idf_gain(base + [row("bm25plus", "rrf", 0.40, 0.936)]))   # R@100만 올라도 유지


def test_final_choice_drops_bm25plus_rows_when_review_idf_is_dropped():
    table = [row("bm25_title3", "rrf", 0.61, 0.93), row("bm25plus", "rrf", 0.62, 0.94),
             row("bm25_title3", "cc", 0.60, 0.935)]
    assert final_choice(table, keep_idf=True) == (table[1], table[1])
    assert final_choice(table, keep_idf=False) == (table[2], table[0])


def test_score_setting_with_alpha_one_scores_dense_alone():
    rng = np.random.default_rng(0)
    n_items, depth = 150, 120
    runs = {name: (np.stack([rng.permutation(n_items)[:depth] for _ in range(4)]),
                   -np.sort(-rng.random((4, depth)), axis=1)) for name in ("bm25", "dense")}
    gold = runs["dense"][0][:, 5]      # 정답 = Dense 6등 → Dense 단독이면 R@10 = 1
    for method, k in (("rrf", 60), ("cc", None)):
        r = score_setting({"bm25": "bm25", "method": method, "k": k, "alpha": 1.0}, runs, "dense", gold, n_items)
        assert r["recall@10"] == 1.0 and r["recall@100"] == 1.0


def test_endpoint_mismatches_flags_single_retriever_rows_that_differ_from_baselines():
    baselines = {"bm25": (0.40, 0.80), "dense": (0.60, 0.90)}
    table = [row("bm25", "rrf", 0.40, 0.80, alpha=0.0), row("bm25", "cc", 0.60, 0.90, alpha=1.0),
             row("bm25", "rrf", 0.55, 0.88, alpha=0.5), row("bm25", "cc", 0.41, 0.80, alpha=0.0)]
    assert endpoint_mismatches(table, baselines, "dense") == [table[3]]
