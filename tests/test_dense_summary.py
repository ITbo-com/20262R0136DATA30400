import json
import sys

import pytest

from scripts.dense_summary import best_epoch, clears_min_gain, main, next_run, pick_length, submission_files
from scripts.dense_train import parse_args, run_name


def test_best_epoch_takes_highest_recall_and_earliest_on_tie():
    history = [{"epoch": 1, "recall@10": 0.50}, {"epoch": 2, "recall@10": 0.55}, {"epoch": 3, "recall@10": 0.55}]
    assert best_epoch(history)["epoch"] == 2


def test_pick_length_prefers_shorter_when_gain_is_tiny():
    assert pick_length({256: 0.50, 384: 0.52, 512: 0.523}) == 384


def test_pick_length_takes_clear_winner():
    assert pick_length({256: 0.50, 384: 0.49, 512: 0.48}) == 256


def test_pick_length_treats_exact_min_gain_as_real_difference():
    # R@10은 1/2000 단위 → 10건 차이 = 정확히 0.005. 부동소수 오차(0.004999…)로 "미만"이 되면 안 된다
    assert pick_length({256: 0.4955, 384: 0.5005}) == 384


def test_clears_min_gain_at_boundary():
    assert clears_min_gain(0.5005 - 0.4955)        # 정확히 0.005 → 채택
    assert not clears_min_gain(0.0045)


# ---------- 그리드 다음 단계 (next_run) ----------

def trainpart_run(r10: float, epoch: int = 2) -> dict:
    return {"history": [{"epoch": epoch, "recall@10": r10, "recall@100": 0.9}], "minutes": 30.0}


# pointwise 후보 = 384 (512와 0.003 차이 → 짧은 쪽), listwise 후보 = 512, 전체 최고 = listwise 512 (0.600)
GRID = {"dense_pointwise_256": trainpart_run(0.500), "dense_pointwise_384": trainpart_run(0.520),
        "dense_pointwise_512": trainpart_run(0.523), "dense_listwise_256": trainpart_run(0.550),
        "dense_listwise_384": trainpart_run(0.560), "dense_listwise_512": trainpart_run(0.600)}
DONE = {"run": "finished"}   # 결과 파일이 있다는 표시


def loader(runs: dict):
    """load_run 흉내: 이름 → 결과, 없으면 None."""
    return lambda name: runs.get(name)


def test_next_run_needs_the_whole_grid():
    with pytest.raises(ValueError):
        next_run(loader({"dense_pointwise_256": trainpart_run(0.5)}))


def test_next_run_retrains_each_loss_finalist_on_full_data_first():
    assert next_run(loader(GRID)) == ("dense_pointwise_384_full",
                                      ["--loss", "pointwise", "--item-len", "384", "--data", "full", "--epochs", "2"])
    runs = {**GRID, "dense_pointwise_384_full": DONE}
    assert next_run(loader(runs)) == ("dense_listwise_512_full",
                                      ["--loss", "listwise", "--item-len", "512", "--data", "full", "--epochs", "2"])


def test_next_run_then_tries_augmentation_on_the_best_setting():
    runs = {**GRID, "dense_pointwise_384_full": DONE, "dense_listwise_512_full": DONE}
    assert next_run(loader(runs)) == ("dense_listwise_512_aug",
                                      ["--loss", "listwise", "--item-len", "512", "--data", "trainpart", "--augment"])


def test_next_run_retrains_augmentation_only_when_it_gains_enough():
    runs = {**GRID, "dense_pointwise_384_full": DONE, "dense_listwise_512_full": DONE}
    gained = {**runs, "dense_listwise_512_aug": trainpart_run(0.605, epoch=3)}     # +0.005 (10건) → 채택
    assert next_run(loader(gained)) == ("dense_listwise_512_aug_full",
                                        ["--loss", "listwise", "--item-len", "512", "--data", "full",
                                         "--epochs", "3", "--augment"])
    assert next_run(loader({**gained, "dense_listwise_512_aug_full": DONE})) is None
    flat = {**runs, "dense_listwise_512_aug": trainpart_run(0.6045, epoch=3)}      # +0.0045 → 채택 안 함
    assert next_run(loader(flat)) is None


def test_main_prints_table_and_next_step(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("scripts.dense_summary.OUTPUT_DIR", tmp_path)
    (tmp_path / "metrics").mkdir()
    for name, run in GRID.items():
        (tmp_path / "metrics" / f"{name}.json").write_text(json.dumps(run), encoding="utf-8")
    main()
    out = capsys.readouterr().out
    assert "python -m scripts.dense_train --loss pointwise --item-len 384 --data full --epochs 2" in out
    assert (tmp_path / "metrics" / "dense_grid.csv").read_text(encoding="utf-8").count("\n") == 7


def test_submission_files_lists_dense_csvs_without_debug(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.dense_summary.OUTPUT_DIR", tmp_path)
    folder = tmp_path / "submissions"
    folder.mkdir()
    for name in ("dense_zeroshot_256.csv", "dense_listwise_512_trainpart.csv", "dense_listwise_512_debug.csv",
                 "dense_zeroshot_debug_256.csv", "bm25.csv"):
        (folder / name).write_text("x", encoding="utf-8")
    assert submission_files() == ["dense_listwise_512_trainpart.csv", "dense_zeroshot_256.csv"]


def test_next_run_names_match_dense_train_outputs(monkeypatch):
    # next_run이 "끝났는지" 확인하는 이름 = dense_train이 실제로 쓰는 metrics 파일 이름이어야 한다 (아니면 같은 실행을 반복)
    fulls = {**GRID, "dense_pointwise_384_full": DONE, "dense_listwise_512_full": DONE}
    states = [GRID, {**GRID, "dense_pointwise_384_full": DONE}, fulls,
              {**fulls, "dense_listwise_512_aug": trainpart_run(0.605, epoch=3)}]
    for runs in states:
        name, args = next_run(loader(runs))
        monkeypatch.setattr(sys, "argv", ["dense_train", *args])
        a = parse_args()
        assert name == run_name(a.loss, a.item_len, a.augment, debug=False) + ("_full" if a.data == "full" else "")
