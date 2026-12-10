import sys

import pytest

from scripts.dense_followup import main, run_logged


def test_run_logged_tees_output_and_appends(tmp_path, capsys):
    log = tmp_path / "logs" / "run.log"
    cmd = [sys.executable, "-c", "print('first'); print('second')"]
    run_logged(cmd, log)
    run_logged(cmd, log)                                  # 같은 로그에 이어 붙인다
    assert log.read_text(encoding="utf-8").splitlines() == ["first", "second", "first", "second"]
    assert capsys.readouterr().out.splitlines() == ["first", "second", "first", "second"]


def test_run_logged_stops_with_child_exit_code(tmp_path):
    log = tmp_path / "run.log"
    with pytest.raises(SystemExit) as e:
        run_logged([sys.executable, "-c", "raise SystemExit(3)"], log)
    assert e.value.code == 3
    assert "실패: exit 3" in log.read_text(encoding="utf-8")     # 왜 멈췄는지 로그에 남는다


def test_main_runs_steps_until_done(monkeypatch):
    steps = [("a", ["--x"]), ("b", ["--y"]), None]
    ran = []
    monkeypatch.setattr("scripts.dense_followup.next_run", lambda: steps[len(ran)])
    monkeypatch.setattr("scripts.dense_followup.run_logged", lambda cmd, log: ran.append((cmd[-1], log.name)))
    main()
    assert ran == [("--x", "a.log"), ("--y", "b.log")]


def test_main_stops_when_a_run_leaves_no_result(monkeypatch):
    # 실행이 끝났는데 결과 파일이 안 생기면 next_run이 같은 단계를 또 고른다 → 무한 반복 대신 멈춰야 한다
    monkeypatch.setattr("scripts.dense_followup.next_run", lambda: ("dense_x_full", ["--a"]))
    monkeypatch.setattr("scripts.dense_followup.run_logged", lambda cmd, log: None)
    with pytest.raises(SystemExit, match="dense_x_full"):
        main()
