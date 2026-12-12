import csv

import numpy as np
import pytest

from scripts.hybrid import (CANDIDATE_DEPTH, CANDIDATE_PARAMS, EQUAL_PARAMS, alpha_variants, candidate_stats,
                            copy_problems, kaggle_settings, main, read_tune_table, train_item_share, write_kaggle)
from scripts.hybrid_files import DENSE_RUN, candidate_path, run_path
from scripts.hybrid_tune import fuse_with
from src.retrieval import load_run, save_run

SUBMIT = {"bm25": "bm25plus", "method": "rrf", "k": 30, "alpha": 0.7}


def test_alpha_variants_stay_within_zero_and_one():
    assert alpha_variants(0.5) == [0.4, 0.6, 0.7]
    assert alpha_variants(0.9) == [0.8, 1.0]
    assert alpha_variants(0.0) == [0.1, 0.2]


def test_kaggle_settings_lists_every_file():
    candidate = {**SUBMIT, "k": 60}
    settings = kaggle_settings("bm25plus", candidate, SUBMIT)
    assert list(settings) == ["bm25plus", "hybrid_equal", "hybrid", "hybrid_cand",
                              "hybrid_alpha0.6", "hybrid_alpha0.8", "hybrid_alpha0.9"]
    assert settings["bm25plus"] is None and settings["hybrid_equal"] == EQUAL_PARAMS
    assert settings["hybrid_alpha0.9"] == {**SUBMIT, "alpha": 0.9}


def test_kaggle_settings_skips_candidate_file_when_same_as_submit():
    assert "hybrid_cand" not in kaggle_settings("bm25_title3", SUBMIT, SUBMIT)


def test_train_item_share_counts_top10_and_top1():
    is_train = np.array([True, False, True] + [False] * 9)            # 행 0, 2만 train 상품
    rows = np.array([list(range(12)), [1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])
    assert train_item_share(rows, is_train) == {"train_share_top10": 4 / 20, "train_share_top1": 0.5}


def test_write_kaggle_writes_validated_top10(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.hybrid.OUTPUT_DIR", tmp_path)
    item_id_list = [f"I{i:02d}" for i in range(12)]
    rows = np.array([list(range(12)), list(range(11, -1, -1))])
    path = write_kaggle("toy", rows, [{"query_id": "TE0"}, {"query_id": "TE1"}], item_id_list)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert path == tmp_path / "submissions" / "toy.csv"
    assert lines[1].split(",")[:3] == ["TE0", "I00", "I01"]
    assert lines[2].split(",")[-1] == "I02"                            # 11등부터는 버린다


def test_write_kaggle_leaves_no_file_when_validation_fails(tmp_path, monkeypatch):
    # 검사에 실패하면 최종 CSV도 임시 CSV도 남지 않아야 한다 (깨진 파일이 제출 목록에 섞이면 안 됨)
    monkeypatch.setattr("scripts.hybrid.OUTPUT_DIR", tmp_path)

    def fail(*args, **kwargs):
        raise ValueError("검사 실패")

    monkeypatch.setattr("scripts.hybrid.validate_submission", fail)
    rows = np.array([list(range(12))])
    with pytest.raises(ValueError):
        write_kaggle("toy", rows, [{"query_id": "TE0"}], [f"I{i:02d}" for i in range(12)])
    assert list((tmp_path / "submissions").glob("*.csv")) == []


def test_kaggle_settings_skips_settings_that_repeat_another_file():
    # 후보 설정 = SUBMIT의 α + 0.2 → 그 α 변형 파일은 hybrid_cand와 같으므로 만들지 않는다
    settings = kaggle_settings("bm25plus", {**SUBMIT, "alpha": 0.9}, SUBMIT)
    assert "hybrid_cand" in settings and "hybrid_alpha0.9" not in settings
    # SUBMIT α = 0.1 → α 0.0 변형 = 강화 BM25 단독 파일과 같다
    low = {**SUBMIT, "alpha": 0.1}
    assert "hybrid_alpha0.0" not in kaggle_settings("bm25plus", low, low)
    # α = 1.0 변형 = Dense 단독 → Dense 단계에서 이미 낸 파일과 같으므로 만들지 않는다
    assert "hybrid_alpha1.0" not in kaggle_settings("bm25plus", {**SUBMIT, "alpha": 0.9}, {**SUBMIT, "alpha": 0.9})


def tune_row(bm25, method, k, alpha, r10, r100, dense="d"):
    return {"dense": dense, "bm25": bm25, "method": method, "k": k, "alpha": alpha,
            "recall@10": r10, "recall@100": r100}


TABLE = [tune_row("bm25_title3", "rrf", 60, 0.5, 0.60, 0.92), tune_row("bm25plus", "rrf", 60, 0.7, 0.62, 0.93),
         tune_row("bm25plus", "cc", None, 0.8, 0.61, 0.95)]
CAND = {"bm25": "bm25plus", "method": "cc", "k": None, "alpha": 0.8}
TUNED_SUBMIT = {"bm25": "bm25plus", "method": "rrf", "k": 60, "alpha": 0.7}
SCORES = {"CANDIDATE_PARAMS": (0.61, 0.95), "SUBMIT_PARAMS": (0.62, 0.93)}


def test_read_tune_table_restores_types(tmp_path):
    path = tmp_path / "hybrid_tune.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(TABLE[0]))
        writer.writeheader()
        writer.writerows(TABLE)
    assert read_tune_table(path) == TABLE


def test_copy_problems_passes_when_constants_match_tuning():
    assert copy_problems(TABLE, "d", "bm25plus", CAND, TUNED_SUBMIT, SCORES) == []


def test_copy_problems_catches_other_dense_wrong_copy_and_stale_runs():
    assert len(copy_problems(TABLE, "other", "bm25plus", CAND, TUNED_SUBMIT, SCORES)) == 1                  # 다른 Dense로 튜닝
    assert len(copy_problems(TABLE, "d", "bm25plus", CAND, {**TUNED_SUBMIT, "alpha": 0.5}, SCORES)) == 1    # 잘못 옮겨 적음
    assert len(copy_problems(TABLE, "d", "bm25plus", CAND, TUNED_SUBMIT,
                             {**SCORES, "SUBMIT_PARAMS": (0.60, 0.93)})) == 1                               # 순위표가 바뀜


def test_candidate_stats_counts_answers_outside_the_negative_range():
    rows = np.arange(36).reshape(3, 12)          # 질의 3개 × 후보 12개
    gold = np.array([0, 22, 99])                 # 1등, 11등, 후보 밖
    with pytest.raises(ValueError):
        candidate_stats(rows, gold, neg_depth=13)   # 후보가 12열뿐
    assert candidate_stats(rows, gold, neg_depth=11) == {"recall@10": 1 / 3, "recall@11": 2 / 3, "outside_top11": 1}


def test_deeper_candidates_keep_the_same_top_100():
    # 후보 깊이 100 → 300: 앞 100개(행·점수)는 그대로여야 재순위화 이전 결과(하이브리드 Kaggle 0.67489)와 이어진다
    # 점수를 반올림해 동점을 만들고, 100등·101등 경계에서도 같은지 본다
    rng = np.random.default_rng(0)
    n_items, depth = 600, 500
    runs = {name: (np.stack([rng.permutation(n_items)[:depth] for _ in range(5)]),
                   -np.sort(-np.round(rng.random((5, depth)), 1), axis=1)) for name in ("bm25plus", "dense")}
    params = {"bm25": "bm25plus", "method": "cc", "k": None, "alpha": 0.6}
    deep_rows, deep_scores = fuse_with(params, runs, "dense", 300, n_items)
    top_rows_, top_scores = fuse_with(params, runs, "dense", 100, n_items)
    assert (deep_scores[:, 99] == deep_scores[:, 100]).any()   # 100등·101등 동점이 실제로 있어야 이 테스트가 의미 있다
    assert np.array_equal(deep_rows[:, :100], top_rows_)
    assert np.array_equal(deep_scores[:, :100], top_scores)


def toy_inputs(tmp_path, monkeypatch, argv, names):
    """상품 320개짜리 장난감 자료와 names 검색기의 순위표만 있는 폴더 (튜닝 표는 없다)."""
    monkeypatch.setattr("scripts.hybrid.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("scripts.hybrid_files.OUTPUT_DIR", tmp_path)
    catalog = [{"item_id": f"I{i:03d}"} for i in range(320)]
    splits = {"trainpart": [{"query_id": f"T{i}", "item_id": f"I{i:03d}"} for i in range(3)],
              "dev": [{"query_id": f"D{i}", "item_id": f"I{i + 10:03d}"} for i in range(2)],
              "test": [{"query_id": f"E{i}"} for i in range(2)]}
    rng = np.random.default_rng(0)
    for split, queries in splits.items():
        for name in names:
            rows = np.stack([rng.permutation(320)[:310] for _ in queries])
            save_run(run_path(name, split), rows, -np.sort(-rng.random(rows.shape), axis=1),
                     [q["query_id"] for q in queries])
    monkeypatch.setattr("scripts.hybrid.load_splits", lambda debug: (catalog, *splits.values()))
    monkeypatch.setattr("sys.argv", ["hybrid", *argv])
    return splits


def test_candidates_only_needs_no_tuning_table_and_writes_nothing_else(tmp_path, monkeypatch):
    # 깨끗한 clone의 run_all.sh: 튜닝 표도 기본 BM25 순위표도 없다
    splits = toy_inputs(tmp_path, monkeypatch, ["--candidates-only"], (DENSE_RUN, CANDIDATE_PARAMS["bm25"]))
    main()
    for split, queries in splits.items():
        rows, _ = load_run(candidate_path(split, False), [q["query_id"] for q in queries])
        assert rows.shape == (len(queries), CANDIDATE_DEPTH)
    assert not (tmp_path / "submissions").exists() and not (tmp_path / "metrics").exists()


def test_default_run_still_stops_without_the_tuning_table(tmp_path, monkeypatch):
    toy_inputs(tmp_path, monkeypatch, [], (DENSE_RUN, "bm25", "bm25plus"))
    with pytest.raises(SystemExit, match="hybrid_tune"):
        main()
    assert not (tmp_path / "candidates").exists()
