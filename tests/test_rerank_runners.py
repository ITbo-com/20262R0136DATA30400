from scripts.hybrid_files import candidate_path
from scripts.rerank_files import predict_metrics_path, choice_path, train_metrics_path
from src.utils import PROJECT_ROOT


def rel(path) -> str:
    """저장소 기준 상대 경로 (셸 스크립트가 쓰는 모양, 슬래시)"""
    return path.relative_to(PROJECT_ROOT).as_posix()


def test_runner_scripts_use_the_names_the_python_code_writes():
    dev = (PROJECT_ROOT / "scripts" / "rerank_dev.sh").read_text(encoding="utf-8")
    test = (PROJECT_ROOT / "scripts" / "rerank_test.sh").read_text(encoding="utf-8")
    # rerank_dev.sh: 준비 완료 표시(trainpart 후보)와 두 방식의 trainpart 학습 기록
    assert rel(candidate_path("trainpart", False)) in dev
    for layout in ("joint", "single"):
        assert rel(train_metrics_path(layout, "trainpart", False)) in dev
    # rerank_test.sh: 선택 파일
    assert rel(choice_path(False)) in test
    # rerank_test.sh: 셸 변수가 들어간 이름 → 변수를 자리표시 방식 X로 바꾸면 파이썬 이름과 같아야 한다
    assert "rerank_predict_${winner}_trainpart.json" in test
    assert "rerank_predict_X_trainpart.json" == predict_metrics_path("X", "trainpart", False).name
    assert "rerank_${winner}_full.json" in test
    assert "rerank_X_full.json" == train_metrics_path("X", "full", False).name
    assert "rerank_predict_${winner}_full.json" in test
    assert "rerank_predict_X_full.json" == predict_metrics_path("X", "full", False).name
    assert "rerank_predict_${loser}_trainpart.json" in test
    assert "rerank_$l.json" in test
    assert "rerank_X.json" == train_metrics_path("X", "trainpart", False).name
