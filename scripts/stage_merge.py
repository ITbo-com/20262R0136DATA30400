"""[7] 두 목록 합치기 → 최종 제출 파일.

test 정답의 약 절반은 train 상품이다(Kaggle: bm25.csv 0.31, bm25_fullpool.csv 0.51). 그래서
새 상품 목록(final_test: train 정답 제외 풀)과 train 상품 목록(final_test_seen: train 정답만)을 하나의 상위 10개로 합친다.
세 방식(fixed / mixture / offset, src/merge.py)의 제출 파일을 모두 만들고, config merge.method로 고른 것을 최종 파일로 쓴다.
- mixture의 softmax 온도 T: dev 최종 점수로 정답 NLL이 가장 작은 값 (dev에는 train 상품 정답이 없어 새 상품 목록 기준)
- offset의 δ: top-1이 train 목록에서 나오는 질의 비율이 π(prior_seen)가 되는 값
dev로는 합치기를 채점할 수 없다(dev 정답은 모두 train 밖). Kaggle 제출로 방식을 고른다.
제출: merged_{fixed,mixture,offset}.csv, 2022100114_final.csv / metrics.json: merge/*
실행: python -m scripts.stage_merge [--debug]
"""
import shutil

from src.merge import calibrate_offset, fit_temperature, fixed_merge, mixture_merge, offset_merge, seen_share
from src.pipeline import start_stage
from src.runs import log_metric
from src.submission import validate_submission

METHODS = ("fixed", "mixture", "offset")


def main() -> None:
    stage, _ = start_stage(__doc__)
    cfg, data = stage.cfg["merge"], stage.data
    if cfg["method"] not in METHODS:
        raise ValueError(f"merge.method는 {METHODS} 중 하나여야 함: {cfg['method']}")
    new, seen, dev = (stage.load("final", s) for s in ("test", "test_seen", "dev"))
    prior = cfg["prior_seen"]
    temperature = fit_temperature(dev.scores, dev.item_idx == data.gold_idx["dev"][:, None], cfg["temperature_grid"])
    offset = calibrate_offset(new, seen, prior)
    print(f"[merge] π = {prior} | mixture T = {temperature} (dev NLL 최소) | offset δ = {offset:.4f}")

    merged = {"fixed": fixed_merge(new, seen, cfg["n_seen"]),
              "mixture": mixture_merge(new, seen, prior, temperature),
              "offset": offset_merge(new, seen, offset)}
    metrics = stage.root / "metrics.json"
    log_metric(metrics, "merge/temperature", temperature)
    log_metric(metrics, "merge/offset", offset)
    paths = {}
    for name, run in merged.items():
        top1, mean_seen = seen_share(run, seen)
        print(f"[merge_{name}] top-1이 train 상품인 질의 {top1:.3f} | 상위 10개 중 train 상품 평균 {mean_seen:.2f}개")
        log_metric(metrics, f"merge/{name}_seen_top1_share", top1)
        log_metric(metrics, f"merge/{name}_seen_mean_in_top10", mean_seen)
        paths[name] = stage.submit(f"merged_{name}", run)

    shutil.copyfile(paths[cfg["method"]], stage.final_path)
    validate_submission(stage.final_path, data.query_ids("test"), set(data.item_ids))
    print(f"최종 제출 파일 (merge.method = {cfg['method']}): {stage.final_path}")


if __name__ == "__main__":
    main()
