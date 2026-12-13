"""시각 신호의 점수표 2개를 dev에서 만든다 (CPU 약 1분). 세기는 고르지 않는다 (src.time_signal의 상수).

  overlap_table: 본 상품 후보의 U(질의 리뷰가 예전 리뷰보다 먼저인 쌍의 수)마다의 점수
                 맞는 상품 = 무작위 5:5 나누기의 이론값, 틀린 후보 = dev 후보 상위 100 중 정답이 아닌 본 상품
  gap_table    : 안 본 상품 후보의 (질의의 가운데 시각 − 설명으로 예측한 시기) 구간마다의 점수
                 맞는 상품 = trainpart 상품을 5겹으로 예측한 차이, 틀린 후보 = dev 후보 상위 100 중 안 본 상품
dev 정답의 시각은 예측을 배울 때 쓰지 않는다.
실행: python -m scripts.time_tune      먼저 필요한 파일: 하이브리드 dev 후보 (python -m scripts.hybrid)
결과: outputs/metrics/time_signal.json → 최종 제출에 쓰려면 configs/로 복사한다 (run_all.sh는 configs/의 기록을 읽기만 한다)
"""
import json
from pathlib import Path

import numpy as np

from scripts.dense_train import load_splits, save_json
from scripts.hybrid_files import tag
from scripts.rerank_files import load_candidates
from src.demand import DEPTH
from src.evaluate import gold_rows
from src.time_signal import (GAP_EDGES, N_REVIEWS, TimeSignal, gap_table, middle_years, overlap_counts, overlap_table,
                             predict_release, release_by_fold, review_times)
from src.utils import OUTPUT_DIR, SEED, require, set_seed


def time_path(debug: bool) -> Path:
    """점수표 기록. 예: outputs/metrics/time_signal.json"""
    return OUTPUT_DIR / "metrics" / f"{tag('time_signal', debug)}.json"


def past_reviews(train: list[dict], item_id_list: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(train 정답 상품의 행 번호, 예전 리뷰 시각 [상품 수 × 5], 예전 리뷰가 있는가 [상품 수])."""
    rows = gold_rows(train, item_id_list)
    times, seen = np.zeros((len(item_id_list), N_REVIEWS), dtype=np.int64), np.zeros(len(item_id_list), dtype=bool)
    times[rows], seen[rows] = review_times(train), True
    return rows, times, seen


def load_signal(catalog: list[dict], train: list[dict], debug: bool) -> TimeSignal:
    """기록된 점수표 + train 리뷰의 시각 + 안 본 상품의 예측 시기."""
    path = require(time_path(debug), "python -m scripts.time_tune  (또는 configs/time_signal.json을 이 이름으로 복사)")
    tables = json.loads(path.read_text(encoding="utf-8"))
    if tables["gap_edges"] != GAP_EDGES.tolist():
        raise SystemExit(f"{path}: 차이 구간이 지금 코드의 GAP_EDGES와 다름 → python -m scripts.time_tune을 다시 실행할 것")
    rows, times, seen = past_reviews(train, [item["item_id"] for item in catalog])
    release, unseen = np.zeros(len(catalog)), np.flatnonzero(~seen)
    if len(unseen):
        release[unseen] = predict_release(catalog, rows, middle_years(times[rows]), unseen)
    return TimeSignal(times, seen, release, np.array(tables["overlap_table"]), np.array(tables["gap_table"]))


def dev_tables(catalog: list[dict], trainpart: list[dict], dev: list[dict], cand_rows: np.ndarray) -> tuple[dict, dict]:
    """dev 후보 [질의 수 × 후보 수] → (점수표 2개, 참고용 통계)."""
    item_id_list = [item["item_id"] for item in catalog]
    _, times, seen = past_reviews(trainpart + dev, item_id_list)
    fit, gold, dev_times = gold_rows(trainpart, item_id_list), gold_rows(dev, item_id_list), review_times(dev)
    wrong_seen = seen[cand_rows] & (cand_rows != gold[:, None])   # 정답의 예전 리뷰는 질의 자신이므로 뺀다
    overlap = overlap_table(overlap_counts(dev_times, times, cand_rows)[wrong_seen])

    years = middle_years(times)
    guess, others = np.zeros(len(catalog)), np.setdiff1d(np.arange(len(catalog)), fit)
    guess[fit] = release_by_fold(catalog, fit, years[fit])
    guess[others] = predict_release(catalog, fit, years[fit], others)
    wrong_unseen = ~seen[cand_rows]
    gap = gap_table(right=years[fit] - guess[fit], wrong=(middle_years(dev_times)[:, None] - guess[cand_rows])[wrong_unseen])
    tables = {"overlap_table": overlap.tolist(), "gap_edges": GAP_EDGES.tolist(), "gap_table": gap.tolist()}
    stats = {"n_wrong_seen": int(wrong_seen.sum()), "n_wrong_unseen": int(wrong_unseen.sum()),
             "dev_correlation": float(np.corrcoef(guess[gold], years[gold])[0, 1]),
             "dev_mae_years": float(np.abs(guess[gold] - years[gold]).mean()),
             "dev_mae_mean_years": float(np.abs(years[gold] - years[fit].mean()).mean())}
    return tables, stats


def main() -> None:
    set_seed(SEED)
    time_path(False).unlink(missing_ok=True)   # 중간에 멈추면 예전 표가 새 결과처럼 남지 않게
    catalog, trainpart, dev, _ = load_splits(False)
    tables, stats = dev_tables(catalog, trainpart, dev, load_candidates("dev", dev, False, DEPTH)[0])
    print(f"틀린 후보: 본 상품 {stats['n_wrong_seen']:,}개, 안 본 상품 {stats['n_wrong_unseen']:,}개")
    print("본 상품, U = 0~12의 점수 (13~25는 거꾸로 같음): " + " ".join(f"{v:+.2f}" for v in tables["overlap_table"][:13]))
    print(f"시기 예측 (dev 정답): 상관 {stats['dev_correlation']:.3f}, 평균 오차 {stats['dev_mae_years']:.2f}년 "
          f"(평균으로 찍으면 {stats['dev_mae_mean_years']:.2f}년)")
    for low, high, value in zip(GAP_EDGES[:-1], GAP_EDGES[1:], tables["gap_table"]):
        print(f"  안 본 상품, 질의 − 예측 {low:+6.2f} ~ {high:+6.2f}년: {value:+.2f}")
    save_json(time_path(False), {**tables, **stats})
    print(f"저장: {time_path(False)} → 최종 제출에 쓰려면 configs/time_signal.json으로 복사")


if __name__ == "__main__":
    main()
