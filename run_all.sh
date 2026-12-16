#!/usr/bin/env bash
# 최종 제출 파일(outputs/2022100114_final.csv)을 처음부터 재현한다.
#   bash run_all.sh           전체 실행 (CUDA GPU 필요, NVIDIA L4에서 8시간 42분)
#   bash run_all.sh --debug   작은 부분집합으로 흐름만 확인 (CPU 가능, 결과 이름에 _debug)
# 고른 값(재순위화 방식, K, α, 일대일 보정 세기, 시각 점수표, 리뷰 정보 계수, 확률 계수)은 configs/의 튜닝 기록을 쓴다. 여기서 다시 튜닝하지 않는다.
# 학습 3개(1, 2, 6)는 기록 JSON과 모델 폴더가 둘 다 있으면 건너뛴다 → 중단된 뒤 다시 실행하면 이어진다.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
export PYTHONUNBUFFERED=1   # 파이프로 넘겨도 출력을 바로바로 내보낸다

flag=""
tag=""
case "${1:-}" in
  "") ;;
  --debug) flag="--debug"; tag="_debug" ;;
  *) echo "알 수 없는 옵션: $1 (--debug만 있음)"; exit 1 ;;
esac
final="outputs/2022100114_final${tag}.csv"
mkdir -p outputs/logs outputs/metrics
exec > >(tee -a "outputs/logs/run_all${tag}.log") 2>&1   # 이후 모든 출력: 화면 + 전체 로그
trap 'echo "[run_all] 중단: exit $? (line $LINENO) $(date)"' ERR
echo "[run_all] 시작 $(date) commit $(git rev-parse --short HEAD 2>/dev/null || echo '알 수 없음')"

# 0) 준비: 몇 시간 뒤가 아니라 지금 멈추도록 먼저 확인한다
if [ -z "$flag" ]; then
  if ! python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "CUDA GPU를 찾을 수 없음 → 중단 (CPU로는 며칠이 걸림). 흐름만 확인하려면: bash run_all.sh --debug"
    exit 1
  fi
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true   # 로그에 실제 GPU 기록
fi
data_dir="${DATA_DIR:-project_release}"
if [ ! -f "$data_dir/catalog.json" ]; then
  echo "데이터를 찾을 수 없음: $data_dir/catalog.json → project_release/를 저장소 루트에 두거나 DATA_DIR을 지정할 것"
  exit 1
fi
rm -f "$final"   # 중간에 멈췄을 때 예전 파일이 새 결과처럼 남지 않게
cp configs/rerank_choice.json "outputs/metrics/rerank_choice${tag}.json"
cp configs/demand_rerank.json "outputs/metrics/demand_rerank${tag}.json"
cp configs/time_signal.json "outputs/metrics/time_signal${tag}.json"
cp configs/meta_signal.json "outputs/metrics/meta_signal${tag}.json"
cp configs/match_prob.json "outputs/metrics/match_prob${tag}.json"

# 학습이 끝까지 간 적이 있는지: trained <기록 JSON> <모델 폴더>
# JSON은 학습이 끝나야 생긴다. 모델 폴더는 epoch 1만 끝나도 생기므로 폴더만 보면 덜 된 모델을 쓰게 된다
trained() {
  [ -f "outputs/metrics/$1.json" ] && [ -d "outputs/models/$2" ] || return 1
  echo "[run_all] $2: 끝난 학습이 있어 건너뜀 (다시 학습하려면 outputs/metrics/$1.json을 지울 것)"
}

# 1) Dense, train 18,000건 (37분): 6)의 오답 후보를 만드는 모델
trained "dense_listwise_384${tag}" "dense_listwise_384${tag}_trainpart" ||
  python -m scripts.dense_train --loss listwise --item-len 384 --data trainpart --epochs 3 $flag
# 2) Dense, train 20,000건 (34분): test 검색용
trained "dense_listwise_384${tag}_full" "dense_listwise_384${tag}_full" ||
  python -m scripts.dense_train --loss listwise --item-len 384 --data full --epochs 3 $flag
# 3) 상품·질의 벡터 (6분)
python -m scripts.dense_encode $flag
# 4) BM25·Dense 순위표 (CPU 4분)
python -m scripts.make_runs $flag
# 5) 하이브리드 후보 (CPU 1분)
python -m scripts.hybrid --candidates-only $flag
# 6) cross-encoder, train 20,000건 (226분)
trained "rerank_single_full${tag}" "rerank_single_full${tag}" ||
  python -m scripts.rerank_train --layout single --data full --epochs 2 $flag
# 7) test 질의마다 후보 200개 채점 (211분)
python -m scripts.rerank_predict --layout single --model full $flag
# 8) 예전 리뷰 점수 2개(설명에 붙이기, 리뷰끼리 비교) + 시각·리뷰 정보 점수 + 일대일 보정 2번 → 형식 검사를 통과한 CSV (CPU 약 4분)
python -m scripts.review --votes --time --meta --unique --base rerank --model full $flag

cp "outputs/submissions/rerank_single_full_unique${tag}.csv" "$final"
echo "[run_all] 완료 $(date) → 최종 제출 파일: $final"
