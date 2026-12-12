"""run_all.sh와 configs/가 파이썬 코드와 어긋나지 않는지 (실제 실행 확인은 bash run_all.sh --debug)."""
import shutil

from scripts.demand import read_strength
from scripts.demand_tune import rerank_source, strength_path
from scripts.rerank_files import choice_path
from src.utils import PROJECT_ROOT

CONFIGS = PROJECT_ROOT / "configs"


def test_committed_choices_can_be_read_and_agree(tmp_path, monkeypatch):
    # run_all.sh처럼 configs/의 기록을 outputs/metrics/로 복사한 뒤, 실제로 읽는 코드로 읽는다
    monkeypatch.setattr("scripts.rerank_files.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("scripts.demand_tune.OUTPUT_DIR", tmp_path)
    (tmp_path / "metrics").mkdir()
    shutil.copy(CONFIGS / "rerank_choice.json", choice_path(False))
    shutil.copy(CONFIGS / "demand_rerank.json", strength_path("rerank", False))
    source = rerank_source(False)
    assert (source["layout"], source["K"], source["alpha"]) == ("single", 100, 0.6)
    assert read_strength("rerank", source, False)["strength"] == 0.05   # 두 기록의 재순위화 설정이 다르면 여기서 멈춘다
