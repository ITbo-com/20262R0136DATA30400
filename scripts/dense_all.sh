#!/usr/bin/env bash
# Task 10 전체 자동 실행 (약 9시간): 디스크·GPU 확인 → GPU debug 확인 → ⓪ + ① 그리드 → 손실별 full 재학습 → ② 증강 (향상 시 full까지).
# 노트북 셀에서 그대로 실행할 것: !bash scripts/dense_all.sh
#   nohup이나 &로 돌리면 커널이 쉬는 것으로 보여 자동 종료가 실행 도중에 인스턴스를 끈다.
# 끝난 단계는 결과 파일을 보고 건너뛴다 → 중간에 끊겨도 다시 실행하면 이어서 진행.
# 브라우저를 닫으면 셀 출력은 사라지므로 전체 출력을 outputs/logs/dense_all.log에도 남긴다.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1   # 파이프로 넘겨도 출력을 바로바로 내보낸다
mkdir -p outputs/logs
exec > >(tee -a outputs/logs/dense_all.log) 2>&1   # 이후 모든 출력: 화면 + 전체 로그
trap 'echo "[dense_all] 중단: exit $? (line $LINENO) $(date)"' ERR
echo "[dense_all] 시작 $(date) commit $(git rev-parse --short HEAD)"

# 1) 디스크: 모델 하나 약 440MB × 최대 10개 → 6GB 이상 필요
free_gb=$(df -Pk . | awk 'NR == 2 {print int($4 / 1024 / 1024)}')
if [ -z "$free_gb" ] || [ "$free_gb" -lt 6 ]; then
  echo "디스크 여유 ${free_gb:-?}GB < 6GB → 중단 (outputs/models의 필요 없는 모델을 지우고 다시 실행)"
  exit 1
fi

# 2) GPU: CPU로 돌면 며칠이 걸리므로 바로 멈춘다
if ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "CUDA GPU를 찾을 수 없음 → 중단"
  exit 1
fi

# 3) GPU debug 확인 (약 3분): 코드를 새로 받았을 수 있으니 매번 돌려 본다
python -m scripts.dense_train --loss pointwise --item-len 512 --data trainpart --debug 2>&1 \
  | tee -a outputs/logs/dense_smoke.log
rm -rf outputs/models/*_debug_*

# 4) ⓪ zero-shot + ① 6개 묶음 → 5) 손실별 full 재학습 + ② 증강
bash scripts/dense_grid.sh
python -m scripts.dense_followup
python -m scripts.dense_summary
echo "[dense_all] 완료 $(date)"
