"""run_all.sh와 configs/가 파이썬 코드와 어긋나지 않는지 (실제 실행 확인은 bash run_all.sh --debug)."""
import json
import re
import shutil

import numpy as np
import pytest

from scripts.demand import output_name, read_strength
from scripts.demand_tune import rerank_source, strength_path
from scripts.dense_train import run_name
from scripts.hybrid_files import DENSE_RUN
from scripts.meta_tune import meta_path
from scripts.rerank_files import choice_path, model_dir, train_metrics_path
from scripts.review import match_path
from scripts.time_tune import time_path
from src.meta_signal import META_NAMES, MetaSignal
from src.one_to_one import match_probability
from src.time_signal import GAP_EDGES, TimeSignal
from src.utils import PROJECT_ROOT, STUDENT_ID

CONFIGS = PROJECT_ROOT / "configs"


def test_committed_choices_can_be_read_and_agree(tmp_path, monkeypatch):
    # run_all.sh처럼 configs/의 기록을 outputs/metrics/로 복사한 뒤, 실제로 읽는 코드로 읽는다
    monkeypatch.setattr("scripts.rerank_files.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("scripts.demand_tune.OUTPUT_DIR", tmp_path)
    (tmp_path / "metrics").mkdir()
    shutil.copy(CONFIGS / "rerank_choice.json", choice_path(False))
    shutil.copy(CONFIGS / "demand_rerank.json", strength_path("rerank", False))
    source = rerank_source(False)
    assert (source["layout"], source["K"], source["alpha"]) == ("single", 200, 0.6)
    assert read_strength("rerank", source, False)["strength"] == 0.05   # 두 기록의 재순위화 설정이 다르면 여기서 멈춘다


def test_committed_time_tables_fit_the_code():
    tables = json.loads((CONFIGS / "time_signal.json").read_text(encoding="utf-8"))
    assert tables["gap_edges"] == GAP_EDGES.tolist()          # 다르면 scripts.review --time이 멈춘다
    overlap, gap = np.array(tables["overlap_table"]), np.array(tables["gap_table"])
    dates = np.array(tables["date_weights"])
    TimeSignal(np.zeros((1, 5)), np.array([True]), np.zeros(1), overlap, gap, dates)   # 길이가 다르면 ValueError
    assert all(np.isfinite(values).all() for values in (overlap, gap, dates))


def test_committed_meta_weights_fit_the_code():
    record = json.loads((CONFIGS / "meta_signal.json").read_text(encoding="utf-8"))
    assert record["fields"] == list(META_NAMES)               # 다르면 scripts.review --meta가 멈춘다
    weights = [np.array(record[name]) for name in ("seen_weights", "unseen_weights")]
    MetaSignal(None, np.zeros((1, 5, len(META_NAMES))), np.zeros((1, len(META_NAMES))), *weights)   # 길이가 다르면 ValueError
    assert all(np.isfinite(values).all() for values in weights)


def test_committed_match_weights_fit_the_code():
    match = json.loads((CONFIGS / "match_prob.json").read_text(encoding="utf-8"))
    prob = match_probability(np.array([[1.0, 0.8, 0.5]]), np.array(match["weights"]), match["missing"])   # 길이가 다르면 ValueError
    assert prob.sum() == pytest.approx(1 - match["missing"]) and (np.diff(prob) < 0).all()


def script(debug: bool) -> str:
    """run_all.sh의 글자. ${tag}를 실행 때의 값으로 바꾼다."""
    return (PROJECT_ROOT / "run_all.sh").read_text(encoding="utf-8").replace("${tag}", "_debug" if debug else "")


@pytest.mark.parametrize("debug", (False, True))
def test_run_all_uses_the_file_names_the_python_code_writes(debug):
    text = script(debug)
    dense = run_name("listwise", 384, False, debug)
    assert run_name("listwise", 384, False, False) == DENSE_RUN
    # 건너뛰기 확인: (기록 JSON, 모델 폴더). _debug가 Dense는 가운데, 재순위화는 끝에 붙는다
    assert re.findall(r'trained "(\S+)" "(\S+)"', text) == [
        (dense, f"{dense}_trainpart"), (f"{dense}_full", f"{dense}_full"),
        (train_metrics_path("single", "full", debug).stem, model_dir("single", "full", debug).name)]
    for path in (choice_path(debug), strength_path("rerank", debug), time_path(debug), meta_path(debug), match_path(debug)):
        assert f'"outputs/metrics/{path.name}"' in text
    final = output_name("rerank", "full", {"layout": "single"}, debug, suffix="unique")
    assert f'"outputs/submissions/{final}.csv"' in text
    assert "scripts.review --votes --time --meta --unique --base rerank --model full" in text   # 이 옵션이 있어야 _unique 파일이 생긴다
    assert f'"outputs/{STUDENT_ID}_final{"_debug" if debug else ""}.csv"' in text


def test_run_all_trains_and_predicts_with_the_committed_choice():
    text = script(False)
    choice = json.loads((CONFIGS / "rerank_choice.json").read_text(encoding="utf-8"))
    winner = choice["winner"]
    assert re.findall(r"rerank_train --layout (\w+) --data full --epochs (\d+)", text) == [
        (winner, str(choice["layouts"][winner]["best_epoch"]))]
    assert re.findall(r"rerank_predict --layout (\w+) --model full", text) == [winner]
