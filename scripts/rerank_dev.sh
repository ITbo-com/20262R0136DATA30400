#!/usr/bin/env bash
# 재순위화 실행 1 (SageMaker 한 셀, 약 5시간, 재순위화 스펙 9-1):
#   디스크·GPU 확인 → GPU 점검(모든 단계 --debug) → 준비(trainpart 후보, 후보 깊이 300) → joint·single 학습(trainpart) → rerank_tune
# 노트북 셀에서 그대로 실행할 것: !bash scripts/rerank_dev.sh
#   nohup이나 &로 돌리면 커널이 쉬는 것으로 보여 자동 종료가 실행 도중에 인스턴스를 끈다 (dense_all.sh와 같은 이유).
# 끝난 단계는 결과 파일을 보고 건너뛴다 → 중간에 끊겨도 다시 실행하면 이어서 진행.
# 끝나면 rerank_tune 결과(승자, K, α, 실행 2 예상 시간·원)를 보고 scripts/rerank_test.sh를 실행한다.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1   # 파이프로 넘겨도 출력을 바로바로 내보낸다
mkdir -p outputs/logs
exec > >(tee -a outputs/logs/rerank_dev.log) 2>&1   # 이후 모든 출력: 화면 + 전체 로그
trap 'echo "[rerank_dev] 중단: exit $? (line $LINENO) $(date)"' ERR
echo "[rerank_dev] 시작 $(date) commit $(git rev-parse --short HEAD)"

# 1) 디스크: 모델 약 90MB × 3 + 순위표·후보·점수 파일 약 1GB → 2GB 이상 필요
free_gb=$(df -Pk . | awk 'NR == 2 {print int($4 / 1024 / 1024)}')
if [ -z "$free_gb" ] || [ "$free_gb" -lt 2 ]; then
  echo "디스크 여유 ${free_gb:-?}GB < 2GB → 중단 (outputs/models에서 Dense 그리드 모델 중 dense_listwise_384_* 이외의 것을 지우고 다시 실행 — dense_listwise_384_trainpart는 준비 단계에 필요)"
  exit 1
fi

# 2) GPU: CPU로 돌면 며칠이 걸리므로 바로 멈춘다
if ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "CUDA GPU를 찾을 수 없음 → 중단"
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true   # 로그에 실제 GPU 기록

# 3) GPU 점검 (몇 분): 모든 단계를 --debug로. 실행 2의 full 학습·test 예측 코드도 여기서 미리 확인한다
python -m scripts.dense_encode --debug
python -m scripts.make_runs --debug
python -m scripts.hybrid_tune --debug
python -m scripts.hybrid --debug
python -m scripts.rerank_train --layout joint --data trainpart --debug
python -m scripts.rerank_train --layout single --data trainpart --debug
python -m scripts.rerank_tune --debug
python -m scripts.rerank_predict --layout joint --model trainpart --debug
python -m scripts.rerank_predict --layout single --model trainpart --debug
python -m scripts.rerank_train --layout joint --data full --debug
python -m scripts.rerank_predict --layout joint --model full --debug
rm -rf outputs/models/*_debug*
rm -f outputs/{embeddings,runs,candidates,rerank,submissions,metrics}/*_debug*
echo "[rerank_dev] GPU 점검 통과 $(date)"

# 4) 준비 (재순위화 스펙 3절). hybrid_trainpart.npz = scripts.hybrid가 마지막에 쓰는 후보 파일 → 있으면 준비가 끝난 것
if [ ! -f outputs/candidates/hybrid_trainpart.npz ]; then
  python -m scripts.dense_encode --skip-existing   # GPU 약 3분: trainpart 질의 18,000개 (나머지 벡터는 하이브리드 단계 것 그대로)
  python -m scripts.make_runs --trainpart-only     # CPU 약 2분: trainpart 순위표 (Dense, 후보 설정의 BM25)
  python -m scripts.hybrid                         # CPU 약 5분: 검산 → 후보 깊이 300 (dev·test·trainpart) + Kaggle 파일 다시 씀
fi

# 5) 학습 (끝나면 metrics JSON이 생김 → 다시 실행하면 건너뜀) → dev 조정
[ -f outputs/metrics/rerank_joint.json ] || python -m scripts.rerank_train --layout joint --data trainpart     # 약 1시간
[ -f outputs/metrics/rerank_single.json ] || python -m scripts.rerank_train --layout single --data trainpart   # 약 3.5시간
python -m scripts.rerank_tune      # CPU 1분 안쪽: K, α, 승자, 실행 2 예상 시간·원
echo "[rerank_dev] 완료 $(date)"
