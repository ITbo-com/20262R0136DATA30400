#!/usr/bin/env bash
# 최종 Kaggle 제출 파일(outputs/2022100114_final.csv)을 처음부터 재현한다.
# 현재 최고 제출: Dense bi-encoder (GPU 필요, scripts/dense_train.py)
# listwise 손실, 상품 384토큰, train 20,000건 3 epoch (dev 그리드 최고 설정) → Kaggle 0.63379
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1

python -m scripts.dense_train --loss listwise --item-len 384 --data full --epochs 3
cp outputs/submissions/dense_listwise_384.csv outputs/2022100114_final.csv
echo "최종 제출 파일: outputs/2022100114_final.csv"
