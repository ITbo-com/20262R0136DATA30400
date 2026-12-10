#!/usr/bin/env bash
# 최종 Kaggle 제출 파일(outputs/2022100114_final.csv)을 처음부터 재현한다.
# 현재 최고 제출: BM25 (파라미터는 scripts/bm25.py의 PARAMS, dev 실험은 python -m scripts.bm25_tune)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1

python -m scripts.bm25
cp outputs/submissions/bm25.csv outputs/2022100114_final.csv
echo "최종 제출 파일: outputs/2022100114_final.csv"
