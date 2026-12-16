"""리뷰 정보 신호(src.meta_signal)의 계수 2벌을 만든다 (CPU 약 2분). 세기는 고르지 않는다 (src.meta_signal의 상수).

  seen_weights  : 본 상품 후보의 특징 20개(날짜 8 + 리뷰 정보 12) → 로그 우도비
                  맞는 상품 = test에서 리뷰 내용으로 확실한 짝 (scripts.time_tune의 sure_pairs), 틀린 후보 = 그 질의의 나머지 본 상품 후보
                  정답 라벨은 쓰지 않는다
  unseen_weights: 안 본 상품 후보의 특징 12개(설명으로 예측한 값과의 차이) → 로그 우도비
                  맞는 상품 = trainpart 상품과 자기 리뷰 (예측은 5겹: 자기 리뷰를 보지 않은 모델), 틀린 후보 = dev 후보 상위 100 중 안 본 상품
dev 정답의 리뷰는 예측을 배울 때 쓰지 않는다.
실행: python -m scripts.meta_tune
먼저 필요한 파일: scripts.time_tune과 같다 + outputs/metrics/time_signal.json (scripts.time_tune 또는 configs/에서 복사)
결과: outputs/metrics/meta_signal.json → 최종 제출에 쓰려면 configs/로 복사한다 (run_all.sh는 configs/의 기록을 읽기만 한다)
"""
import json
from pathlib import Path

import numpy as np

from scripts.demand_tune import load_base
from scripts.dense_train import load_splits, save_json
from scripts.hybrid_files import run_path, tag
from scripts.rerank_files import load_candidates
from scripts.time_tune import load_signal, past_reviews, sure_pairs
from src.demand import DEPTH
from src.evaluate import gold_rows
from src.meta_signal import GUESS_FEATURES, META_NAMES, PAIR_FEATURES, MetaSignal, guess_features, review_meta
from src.retrieval import load_run
from src.time_signal import DATE_FEATURES, fit_date_weights, middle_years, predict_values, review_times, values_by_fold
from src.utils import OUTPUT_DIR, SEED, require, set_seed


def meta_path(debug: bool) -> Path:
    """계수 기록. 예: outputs/metrics/meta_signal.json"""
    return OUTPUT_DIR / "metrics" / f"{tag('meta_signal', debug)}.json"


def past_meta(train: list[dict], rows: np.ndarray, n_items: int) -> np.ndarray:
    """예전 리뷰의 정보 [상품 수 × 5 × 4]. rows = train 정답 상품의 행 번호. 리뷰가 없는 상품은 0."""
    reviews = review_meta(train)
    meta = np.zeros((n_items, *reviews.shape[1:]))
    meta[rows] = reviews
    return meta


def load_meta_signal(catalog: list[dict], train: list[dict], debug: bool) -> MetaSignal:
    """기록된 계수 + train 리뷰의 정보 + 안 본 상품의 예측값 (시각 쪽 재료는 load_signal)."""
    path = require(meta_path(debug), "python -m scripts.meta_tune  (또는 configs/meta_signal.json을 이 이름으로 복사)")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["fields"] != list(META_NAMES):
        raise SystemExit(f"{path}: 리뷰 정보의 순서 {record['fields']} ≠ 지금 코드 {list(META_NAMES)} → python -m scripts.meta_tune을 다시 실행할 것")
    time = load_signal(catalog, train, debug)
    rows = gold_rows(train, [item["item_id"] for item in catalog])
    item_meta = past_meta(train, rows, len(catalog))
    guessed, unseen = np.zeros((len(catalog), len(META_NAMES))), np.flatnonzero(~time.seen)
    if len(unseen):
        guessed[unseen] = predict_values(catalog, rows, item_meta[rows].mean(axis=1), unseen)
    return MetaSignal(time, item_meta, guessed, np.array(record["seen_weights"]), np.array(record["unseen_weights"]))


def learn_seen_weights(signal: MetaSignal, queries: list[dict], rows: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """확실한 짝 (질의 queries[i], 상품 gold[i])과 후보 rows [질의 수 × 후보 수]로 배운 본 상품의 계수."""
    known = signal.time.seen[rows]
    features = signal.seen_features(review_times(queries), review_meta(queries), rows)
    return fit_date_weights(features[known], (rows == gold[:, None])[known])


def learn_unseen_weights(catalog: list[dict], trainpart: list[dict], dev: list[dict], cand_rows: np.ndarray,
                         gap: np.ndarray) -> tuple[np.ndarray, dict]:
    """dev 후보 [질의 수 × 후보 수] → (안 본 상품의 계수, 참고용 통계)."""
    item_id_list = [item["item_id"] for item in catalog]
    _, _, seen = past_reviews(trainpart + dev, item_id_list)
    fit, gold = gold_rows(trainpart, item_id_list), gold_rows(dev, item_id_list)
    own_times, own_meta = review_times(trainpart), review_meta(trainpart)
    dev_times, dev_meta = review_times(dev), review_meta(dev)

    # 예측할 값 5개: 시기(년) + 정보 4가지의 평균
    values = np.column_stack([middle_years(own_times), own_meta.mean(axis=1)])
    guess, others = np.zeros((len(catalog), values.shape[1])), np.setdiff1d(np.arange(len(catalog)), fit)
    guess[fit] = values_by_fold(catalog, fit, values)
    guess[others] = predict_values(catalog, fit, values, others)

    right = guess_features(gap, own_times, own_meta, guess[fit][:, None, 0], guess[fit][:, None, 1:])[:, 0]
    wrong = guess_features(gap, dev_times, dev_meta, guess[cand_rows][..., 0], guess[cand_rows][..., 1:])[~seen[cand_rows]]
    weights = fit_date_weights(np.concatenate([right, wrong]), np.repeat([True, False], [len(right), len(wrong)]))
    actual = dev_meta.mean(axis=1)
    return weights, {"n_right_unseen": len(right), "n_wrong_unseen": len(wrong), "dev_correlation": {
        name: float(np.corrcoef(guess[gold, 1 + f], actual[:, f])[0, 1]) for f, name in enumerate(META_NAMES)}}


def main() -> None:
    set_seed(SEED)
    meta_path(False).unlink(missing_ok=True)   # 중간에 멈추면 예전 계수가 새 결과처럼 남지 않게
    catalog, trainpart, dev, test = load_splits(False)
    train = trainpart + dev
    time = load_signal(catalog, train, False)
    n_items, rows = len(catalog), gold_rows(train, [item["item_id"] for item in catalog])

    (ranked, _), _ = load_base("rerank", "test", test, False, "full")
    votes = load_run(require(run_path("reviews_only", "test"), "python -m scripts.review --votes"), [q["query_id"] for q in test])
    sure = sure_pairs(ranked, votes)
    blank = MetaSignal(time, past_meta(train, rows, n_items), np.zeros((n_items, len(META_NAMES))),   # 특징만 만들 때는 계수가 필요 없다
                       np.zeros(DATE_FEATURES + PAIR_FEATURES + 1), np.zeros(GUESS_FEATURES + 1))
    seen_weights = learn_seen_weights(blank, [test[i] for i in sure], load_candidates("test", test, False, DEPTH)[0][sure], ranked[sure, 0])
    print(f"본 상품의 계수 (확실한 짝 {len(sure):,}개, 마지막은 상수): " + " ".join(f"{w:+.3f}" for w in seen_weights))

    unseen_weights, stats = learn_unseen_weights(catalog, trainpart, dev, load_candidates("dev", dev, False, DEPTH)[0], time.gap)
    print(f"안 본 상품의 계수 (맞는 짝 {stats['n_right_unseen']:,}개, 틀린 짝 {stats['n_wrong_unseen']:,}개): "
          + " ".join(f"{w:+.3f}" for w in unseen_weights))
    print("설명으로 예측한 평균의 상관 (dev 정답): " + ", ".join(f"{name} {value:.3f}" for name, value in stats["dev_correlation"].items()))
    save_json(meta_path(False), {"fields": list(META_NAMES), "seen_weights": seen_weights.tolist(),
                                 "unseen_weights": unseen_weights.tolist(), "n_sure_pairs": len(sure), **stats})
    print(f"저장: {meta_path(False)} → 최종 제출에 쓰려면 configs/meta_signal.json으로 복사")


if __name__ == "__main__":
    main()
