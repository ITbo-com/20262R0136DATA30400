#!/usr/bin/env bash
# ⓪ zero-shot + ① 6개 묶음(trainpart)을 연달아 실행한다. 로그: outputs/logs/<이름>.log
# 이미 결과 파일이 있는 실행은 건너뛴다 → 중간에 끊겨도 다시 실행하면 이어서 진행. 로그는 이어 붙인다(-a).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1   # tee로 넘겨도 출력을 바로바로 내보낸다 (epoch마다 dev 점수를 실행 중에 확인)
mkdir -p outputs/logs

if [ ! -f outputs/metrics/dense_zeroshot.json ]; then
  python -m scripts.dense_zeroshot 2>&1 | tee -a outputs/logs/dense_zeroshot.log
fi
for loss in listwise pointwise; do
  for len in 256 384 512; do
    if [ -f "outputs/metrics/dense_${loss}_${len}.json" ]; then
      echo "건너뜀: dense_${loss}_${len} (이미 있음)"
      continue
    fi
    python -m scripts.dense_train --loss "$loss" --item-len "$len" --data trainpart 2>&1 \
      | tee -a "outputs/logs/dense_${loss}_${len}.log"
  done
done
python -m scripts.dense_summary
