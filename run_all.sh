#!/usr/bin/env bash
# 최종 Kaggle 제출 파일(outputs/2022100114_final.csv)을 처음부터 재현한다.
# 현재 단계: 랜덤 베이스라인 (최종 방법이 정해지면 아래 단계를 교체)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1

python -m scripts.dummy_baseline
