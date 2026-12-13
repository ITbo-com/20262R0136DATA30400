"""일대일 보정을 test에 적용 → Kaggle 파일 (CPU 1분 안쪽).

세기는 scripts.demand_tune이 dev에서 고른 값(outputs/metrics/demand_<순위표>.json)을 읽는다.
인기는 test 19,858건의 bm25plus 순위표로 센다 → test 질의를 함께 보고 추론한다 (보고서에 밝힐 것).
실행: python -m scripts.demand [--base hybrid rerank] [--model trainpart full] [--debug]
먼저 필요한 파일: bm25plus test 순위표, 하이브리드 test 후보, (rerank) scripts.rerank_predict의 test 점수와 기록
결과:
  outputs/submissions/hybrid_demand.csv                 하이브리드 + 일대일 보정
  outputs/submissions/rerank_<방식>[_full]_demand.csv   재순위화(고른 K, α) + 일대일 보정
  outputs/metrics/demand.json                           파일마다 세기, dev 이득, 보정 전 상위 10과 겹치는 비율, train 상품 비율
"""
import argparse
import json

import numpy as np

from scripts.dense_train import load_splits, save_json
from scripts.demand_tune import BASES, load_base, load_demand, rerank_source, strength_path
from scripts.hybrid import train_item_share, write_kaggle
from scripts.hybrid_files import tag
from scripts.rerank_files import predict_metrics_path, submission_name
from src.demand import apply_demand
from src.evaluate import gold_rows
from src.utils import OUTPUT_DIR, SEED, TOP_K, require, set_seed

MODELS = ("trainpart", "full")   # test 점수를 매긴 cross-encoder


def targets(bases: list[str], models: list[str]) -> list[tuple[str, str]]:
    """만들 파일 (순위표, 모델). 하이브리드 test 후보는 full Dense로 만든 것 하나뿐이다."""
    return [(base, model) for base in bases for model in (models if base == "rerank" else ["full"])]


def output_name(base: str, model: str, source: dict | None, debug: bool, suffix: str = "demand") -> str:
    """Kaggle 파일 이름 = 보정 전 이름 + _demand. 예: hybrid_demand, rerank_single_full_demand (scripts.review는 _review)"""
    name = submission_name(source["layout"], model, fused=False, debug=False) if base == "rerank" else base
    return tag(f"{name}_{suffix}", debug)


def read_strength(base: str, source: dict | None, debug: bool) -> dict:
    """dev에서 고른 세기 기록. 고른 뒤에 재순위화 설정(방식, K, α)이 바뀌었으면 그 세기는 다른 순위표의 것 → 멈춘다."""
    how = f"python -m scripts.demand_tune --base {base}" + (" --debug" if debug else "")
    path = require(strength_path(base, debug), how)
    choice = json.loads(path.read_text(encoding="utf-8"))
    if choice["source"] != source:
        raise SystemExit(f"{path}: 세기를 고를 때의 재순위화 설정 {choice['source']} ≠ 지금 {source}\n먼저 실행: {how}")
    return choice


def make_plan(bases: list[str], models: list[str], debug: bool, suffix: str = "demand") -> list[tuple[str, str, str, dict]]:
    """만들 파일마다 (순위표, 모델, 파일 이름, 세기 기록). 준비가 덜 된 대상(세기, 재순위화 설정, test 예측 기록)이 하나라도 있으면 멈춘다.

    test 점수는 고른 K 이상으로 채점했어야 한다. 더 깊게 채점한 파일은 앞 K개만 쓴다 (K 200 점수로 K 100 파일도 만들 수 있다).
    """
    plan = []
    for base, model in targets(bases, models):
        source = rerank_source(debug) if base == "rerank" else None
        if source:
            how = f"python -m scripts.rerank_predict --layout {source['layout']} --model {model}" + (" --debug" if debug else "")
            path = require(predict_metrics_path(source["layout"], model, debug), how)
            scored = json.loads(path.read_text(encoding="utf-8"))["K"]
            if scored < source["K"]:
                raise SystemExit(f"{path}: test 후보를 {scored}개만 채점함 < 고른 K {source['K']}\n먼저 실행: {how}")
        plan.append((base, model, output_name(base, model, source, debug, suffix), read_strength(base, source, debug)))
    return plan


def kept_share(before: np.ndarray, after: np.ndarray) -> float:
    """보정 전후 상위 목록이 겹치는 상품 비율 (순서 무관). 너무 낮으면 보정이 지나친 것."""
    return float((before[:, :, None] == after[:, None, :]).any(axis=2).mean())


def main() -> None:
    p = argparse.ArgumentParser(description="일대일 보정 test 적용 + Kaggle 파일")
    p.add_argument("--base", nargs="+", choices=BASES, default=list(BASES), help="보정할 순위표")
    p.add_argument("--model", nargs="+", choices=MODELS, default=list(MODELS), help="(rerank) test 점수를 매긴 모델")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)

    # 1) 파일을 쓰기 전에 모든 대상의 준비를 확인한다
    plan = make_plan(args.base, args.model, args.debug)
    for _, _, name, _ in plan:   # 중간에 멈춰도 예전 파일이 새 결과처럼 남지 않게
        (OUTPUT_DIR / "submissions" / f"{name}.csv").unlink(missing_ok=True)

    # 2) 인기는 한 번만 세고, 순위표마다 자기 세기로 보정한다
    catalog, trainpart, dev, test = load_splits(args.debug)
    id_list = [item["item_id"] for item in catalog]
    is_train = np.zeros(len(catalog), dtype=bool)
    is_train[gold_rows(trainpart + dev, id_list)] = True   # train 20,000건의 정답 상품
    demand = load_demand("test", {"test": test}, len(catalog), args.debug)
    print(f"인기: test {len(test):,}건 투표 → 평균 {demand.mean():.2f}, 중앙값 {np.median(demand):.2f}, 최대 {demand.max():.1f}")
    files = {}
    for base, model, name, choice in plan:
        (rows, scores), _ = load_base(base, "test", test, args.debug, model)
        ranked, _ = apply_demand(rows, scores, demand, choice["strength"])
        path = write_kaggle(name, ranked, test, id_list)
        f = files[name] = {"file": str(path), "base": base, "model": model, "strength": choice["strength"],
                           "dev_gain": choice["gain"], "source": choice["source"],
                           "kept_top10": kept_share(rows[:, :TOP_K], ranked[:, :TOP_K]), **train_item_share(ranked, is_train)}
        print(f"  {path.name:36s} 세기 {f['strength']} (dev {f['dev_gain']:+.4f}) | 보정 전 상위 10과 겹침 {f['kept_top10']:.3f} | "
              f"train 상품 비율: 상위10 {f['train_share_top10']:.3f}, 1등 {f['train_share_top1']:.3f}")
    save_json(OUTPUT_DIR / "metrics" / f"{tag('demand', args.debug)}.json", files)


if __name__ == "__main__":
    main()
