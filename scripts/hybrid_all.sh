#!/usr/bin/env bash
# 하이브리드 단계 SageMaker 한 셀 실행 (약 30분): Dense 벡터 저장(GPU) → 순위표(CPU) → dev 튜닝(CPU).
# 노트북 셀에서 그대로 실행할 것: !bash scripts/hybrid_all.sh
#   nohup이나 &로 돌리면 커널이 쉬는 것으로 보여 자동 종료가 실행 도중에 인스턴스를 끈다 (dense_all.sh와 같은 이유).
# 사용할 Dense 모델은 scripts/hybrid_files.py의 DENSE_RUN 한 곳에서 정한다.
# 끝나면 마지막의 ③, ④를 scripts/hybrid.py 상수에 옮겨 적고 python -m scripts.hybrid를 실행한다.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1   # 파이프로 넘겨도 출력을 바로바로 내보낸다
mkdir -p outputs/logs
exec > >(tee -a outputs/logs/hybrid_all.log) 2>&1   # 이후 모든 출력: 화면 + 전체 로그
trap 'echo "[hybrid_all] 중단: exit $? (line $LINENO) $(date)"' ERR
echo "[hybrid_all] 시작 $(date) commit $(git rev-parse --short HEAD)"

# 1) 디스크: 벡터 약 0.4GB + 순위표 약 0.7GB → 2GB 이상 필요
free_gb=$(df -Pk . | awk 'NR == 2 {print int($4 / 1024 / 1024)}')
if [ -z "$free_gb" ] || [ "$free_gb" -lt 2 ]; then
  echo "디스크 여유 ${free_gb:-?}GB < 2GB → 중단 (outputs/models의 필요 없는 모델을 지우고 다시 실행)"
  exit 1
fi

# 2) GPU: CPU로 상품 5만 개를 두 번 인코딩하면 너무 오래 걸린다
if ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "CUDA GPU를 찾을 수 없음 → 중단"
  exit 1
fi

python -m scripts.dense_encode    # GPU 약 8~13분: trainpart 모델(상품 + dev + trainpart 질의), full 모델(상품 + test)
python -m scripts.make_runs       # CPU 약 12분: Dense + BM25 3종의 dev/test 순위표 + trainpart 순위표(Dense, 후보 BM25)
python -m scripts.hybrid_tune     # CPU 약 6~10분: 297개 설정 → ③ 리뷰 IDF 판단, ④ 최종 선택
echo "[hybrid_all] 완료 $(date)"
