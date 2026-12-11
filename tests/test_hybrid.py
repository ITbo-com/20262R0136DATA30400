import numpy as np

from scripts.hybrid import EQUAL_PARAMS, alpha_variants, kaggle_settings, train_item_share, write_kaggle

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


def test_kaggle_settings_skips_settings_that_repeat_another_file():
    # 후보 설정 = SUBMIT의 α + 0.2 → 그 α 변형 파일은 hybrid_cand와 같으므로 만들지 않는다
    settings = kaggle_settings("bm25plus", {**SUBMIT, "alpha": 0.9}, SUBMIT)
    assert "hybrid_cand" in settings and "hybrid_alpha0.9" not in settings
    # SUBMIT α = 0.1 → α 0.0 변형 = 강화 BM25 단독 파일과 같다
    low = {**SUBMIT, "alpha": 0.1}
    assert "hybrid_alpha0.0" not in kaggle_settings("bm25plus", low, low)
