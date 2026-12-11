import numpy as np

from scripts.recall_curve import recall_curve, score_curve, usable_ks


def test_recall_curve_reports_recall_for_each_k():
    # 질의 2개: 정답 2는 3등, 정답 3은 4등
    rows = np.array([[3, 1, 2, 0], [0, 1, 2, 3]])
    gold = np.array([2, 3])
    assert recall_curve(rows, gold, (1, 3, 4)) == {"recall@1": 0.0, "recall@3": 0.5, "recall@4": 1.0}


def test_usable_ks_drop_ks_deeper_than_runs():
    # --debug의 작은 catalog에서는 순위표 깊이가 1000보다 얕다
    assert usable_ks((10, 100, 500, 1000), depth=607) == [10, 100, 500]
    assert usable_ks((10, 100, 1000), depth=1000) == [10, 100, 1000]


def test_score_curve_with_alpha_one_matches_dense_alone():
    rng = np.random.default_rng(0)
    n_items, depth = 150, 120
    runs = {name: (np.stack([rng.permutation(n_items)[:depth] for _ in range(4)]),
                   -np.sort(-rng.random((4, depth)), axis=1)) for name in ("bm25", "dense")}
    dense_rows = runs["dense"][0]
    gold = np.array([dense_rows[0, 3], dense_rows[1, 30], dense_rows[2, 70], dense_rows[3, 110]])   # Dense 4·31·71·111등
    ks = (10, 50, 100)
    for method, k in (("rrf", 60), ("cc", None)):
        r = score_curve({"bm25": "bm25", "method": method, "k": k, "alpha": 1.0}, runs, "dense", gold, n_items, ks)
        assert r["method"] == method and r["alpha"] == 1.0                     # 설정 값도 표 한 줄에 남긴다
        assert [r[f"recall@{k}"] for k in ks] == [0.25, 0.5, 0.75]           # Dense 단독과 같다
