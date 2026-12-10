"""그리드 다음 단계 자동 실행 (Task 10 Step 5~6): 손실별 full 재학습 → 증강 trainpart → (향상 시) 증강 full.

무엇을 돌릴지는 dense_summary.next_run이 결과 파일 상태를 보고 정한다 → 중간에 끊겨도 다시 실행하면 이어서 진행.
실행: python -m scripts.dense_followup   (보통은 scripts/dense_all.sh가 부른다)
로그: outputs/logs/<결과 이름>.log
"""
import subprocess
import sys
from pathlib import Path

from scripts.dense_summary import next_run
from src.utils import OUTPUT_DIR


def run_logged(cmd: list[str], log_path: Path) -> None:
    """명령을 실행하며 출력을 화면과 로그 파일(이어 붙이기)에 함께 쓴다 (셸의 `| tee -a`). 실패하면 이유를 남기고 멈춘다."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log, \
            subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        proc.wait()
        if proc.returncode != 0:
            # 음수 = 신호로 강제 종료 (-9: 메모리 부족으로 OS가 죽였을 가능성). 이때는 traceback이 없으므로 여기서 남긴다
            reason = " (신호로 강제 종료 — -9면 메모리 부족 의심)" if proc.returncode < 0 else ""
            msg = f"[followup] 실패: exit {proc.returncode}{reason}\n"
            sys.stdout.write(msg)
            log.write(msg)
    if proc.returncode != 0:
        # 셸 관례: 신호 N으로 죽으면 종료 코드 128 + N
        raise SystemExit(proc.returncode if proc.returncode > 0 else 128 - proc.returncode)


def main() -> None:
    started = set()
    while (step := next_run()) is not None:
        name, args = step
        if name in started:     # 돌렸는데도 결과 파일이 없으면 같은 단계를 끝없이 반복하게 된다 → 멈춘다
            raise SystemExit(f"{name}: 실행은 끝났는데 결과 파일이 없음 → 중단")
        started.add(name)
        print(f"[followup] {name}: python -m scripts.dense_train {' '.join(args)}", flush=True)
        run_logged([sys.executable, "-m", "scripts.dense_train", *args], OUTPUT_DIR / "logs" / f"{name}.log")
    print("[followup] 그리드 다음 단계 모두 완료", flush=True)


if __name__ == "__main__":
    main()
