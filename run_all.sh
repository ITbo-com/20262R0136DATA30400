#!/usr/bin/env bash
# 최종 Kaggle 제출 파일(outputs/2022100114_final.csv)을 처음부터 재현한다.
# 이미 끝난 단계는 건너뛴다 (다시 계산하려면 해당 스크립트에 --force).
# 인자는 모든 단계에 그대로 전달된다. 예: bash run_all.sh --debug
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1

python -m scripts.stage_bm25 "$@"            # [1] BM25 (CPU)
python -m scripts.stage_category "$@"        # [C] 카테고리 분류기 (CPU)
python -m scripts.stage_dense_zeroshot "$@"  # [2a] dense zero-shot (GPU)
python -m scripts.stage_dense_finetune "$@"  # [2b] bi-encoder fine-tuning (GPU)
python -m scripts.stage_candidates "$@"      # [3] RRF 후보 (CPU)
python -m scripts.stage_reranker "$@"        # [4] cross-encoder 재정렬 (GPU)
python -m scripts.stage_ltr "$@"             # [5][6] LambdaMART + 후처리 (새 상품 목록·train 상품 목록)
python -m scripts.stage_merge "$@"           # [7] 두 목록 합치기 → 최종 제출 파일
