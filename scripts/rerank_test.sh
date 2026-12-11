#!/usr/bin/env bash
# 재순위화 실행 2 (SageMaker 한 셀, 재순위화 스펙 9-3): rerank_choice.json의 승자부터, 중간에 멈춰도 중요한 것이 먼저 남도록
#   승자 trainpart test 예측 → 승자 full 학습 → 승자 full test 예측 → 진 방식 trainpart test 예측 (--skip-loser면 생략)
# 노트북 셀에서 그대로: !bash scripts/rerank_test.sh   또는   !bash scripts/rerank_test.sh --skip-loser
# 끝난 단계는 결과 파일을 보고 건너뛴다 → 중간에 끊겨도 다시 실행하면 이어서 진행.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1
skip_loser=0
if [ "${1:-}" = "--skip-loser" ]; then
  skip_loser=1
elif [ -n "${1:-}" ]; then
  echo "알 수 없는 옵션: $1 (--skip-loser만 있음)"
  exit 1
fi
mkdir -p outputs/logs
exec > >(tee -a outputs/logs/rerank_test.log) 2>&1
trap 'echo "[rerank_test] 중단: exit $? (line $LINENO) $(date)"' ERR
echo "[rerank_test] 시작 $(date) commit $(git rev-parse --short HEAD) skip_loser=$skip_loser"

free_gb=$(df -Pk . | awk 'NR == 2 {print int($4 / 1024 / 1024)}')
if [ -z "$free_gb" ] || [ "$free_gb" -lt 1 ]; then
  echo "디스크 여유 ${free_gb:-?}GB < 1GB → 중단"
  exit 1
fi
if ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "CUDA GPU를 찾을 수 없음 → 중단"
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true   # 로그에 실제 GPU 기록
if [ ! -f outputs/metrics/rerank_choice.json ]; then
  echo "outputs/metrics/rerank_choice.json 없음 → 먼저 scripts/rerank_dev.sh"
  exit 1
fi

winner=$(python -c "import json; print(json.load(open('outputs/metrics/rerank_choice.json', encoding='utf-8'))['winner'])")
if [ "$winner" = "joint" ]; then loser=single; else loser=joint; fi
echo "승자 $winner, 진 방식 $loser"
m=outputs/metrics
[ -f "$m/rerank_predict_${winner}_trainpart.json" ] || python -m scripts.rerank_predict --layout "$winner" --model trainpart
[ -f "$m/rerank_${winner}_full.json" ] || python -m scripts.rerank_train --layout "$winner" --data full
[ -f "$m/rerank_predict_${winner}_full.json" ] || python -m scripts.rerank_predict --layout "$winner" --model full
if [ "$skip_loser" = 0 ]; then
  [ -f "$m/rerank_predict_${loser}_trainpart.json" ] || python -m scripts.rerank_predict --layout "$loser" --model trainpart
fi
echo "Kaggle 제출 파일 (완료 표시가 있는 예측만):"
python - <<'EOF'
import json, pathlib
for p in sorted(pathlib.Path("outputs/metrics").glob("rerank_predict_*.json")):
    if p.stem.endswith("_debug"):
        continue
    for name, f in json.loads(p.read_text(encoding="utf-8"))["files"].items():
        print(f"  {f['file']}  (α={f['alpha']}, {p.stem})")
EOF
echo "[rerank_test] 완료 $(date)"
