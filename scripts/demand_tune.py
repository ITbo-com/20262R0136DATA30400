"""일대일 보정의 세기 고르기 (CPU 1분 안쪽): dev에서 순위표마다 세기 21개 → 좋은 구간의 가운데.

  인기: bm25plus 순위표에서 dev 2,000건 + trainpart 18,000건이 함께 투표 (test 19,858건과 같은 규모).
        dev끼리만 경쟁시키면 보정이 오히려 손해로 나온다 (2026-12-12 측정: 세기 0.07에서 −1.2%p).
        Dense·cross-encoder 점수는 trainpart 질의를 학습 때 봐서 부풀려져 있으므로 쓰지 않는다.
  세기: 최고 R@10과 0.005 미만 차이인 이어진 구간의 가운데 (너무 세면 급히 떨어지므로 최고점보다 안전하다)
  검산 (틀리면 선택 파일을 쓰지 않고 멈춤): ① 세기 0 = 보정 전  ② 재순위화 순위표 = rerank_choice.json의 기록
실행: python -m scripts.demand_tune [--base hybrid rerank] [--debug]
먼저 필요한 파일: bm25plus의 dev·trainpart 순위표, 하이브리드 dev 후보, (rerank) dev 점수와 rerank_choice.json
결과: outputs/metrics/demand_tune_<순위표>.csv, outputs/metrics/demand_<순위표>.json (scripts.demand가 읽는다)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.dense_summary import clears_min_gain
from scripts.dense_train import load_splits, save_json
from scripts.hybrid import CANDIDATE_PARAMS
from scripts.hybrid_files import run_path, tag
from scripts.rerank_files import KS, choice_path, load_candidates, score_path
from src.demand import DEPTH, FLOOR, TEMPERATURE, apply_demand, item_demand
from src.evaluate import gold_rows, recall_at_k_rows
from src.fusion import Run
from src.rerank import fuse_rerank_run, load_scores
from src.retrieval import load_run
from src.utils import OUTPUT_DIR, SEED, TOP_K, require, set_seed

BASES = ("hybrid", "rerank")                             # 보정할 순위표
STRENGTHS = tuple(round(i * 0.01, 2) for i in range(21))   # 0, 0.01, ..., 0.20
DEMAND_BM25 = CANDIDATE_PARAMS["bm25"]                   # 인기를 세는 순위표 (trainpart 순위표가 있는 BM25)
# 채점할 split → 함께 투표할 split들. test에 train 질의는 넣지 않는다: train 정답 상품도 test에서 다시 정답이 된다
COMPETITORS = {"dev": ("dev", "trainpart"), "test": ("test",)}


def strength_path(base: str, debug: bool) -> Path:
    """고른 세기. 예: outputs/metrics/demand_rerank.json"""
    return OUTPUT_DIR / "metrics" / f"{tag(f'demand_{base}', debug)}.json"


def table_path(base: str, debug: bool) -> Path:
    return OUTPUT_DIR / "metrics" / f"{tag(f'demand_tune_{base}', debug)}.csv"


def load_demand(split: str, queries: dict[str, list[dict]], n_items: int, debug: bool) -> np.ndarray:
    """split을 채점할 때 쓰는 상품별 인기 [상품 수]."""
    how = "python -m scripts.make_runs --bm25-only" + (" --debug" if debug else "")
    runs = [load_run(require(run_path(tag(DEMAND_BM25, debug), s), how + (" --trainpart-only" if s == "trainpart" else "")),
                     [q["query_id"] for q in queries[s]]) for s in COMPETITORS[split]]
    return item_demand(runs, n_items)


def rerank_source(debug: bool) -> dict:
    """지금 고른 재순위화 설정 {layout, K, alpha, recall@10} (rerank_tune의 승자)."""
    how = "python -m scripts.rerank_tune" + (" --debug" if debug else "")
    choice = json.loads(require(choice_path(debug), how).read_text(encoding="utf-8"))
    chosen = choice["layouts"][choice["winner"]]
    return {"layout": choice["winner"], **{key: chosen[key] for key in ("K", "alpha", "recall@10")}}


def load_base(base: str, split: str, queries: list[dict], debug: bool,
              model_data: str = "trainpart") -> tuple[Run, dict | None]:
    """보정할 순위표 (하이브리드 상위 DEPTH개, 재순위화 상위 K개) + (rerank) 그 순위표를 만든 설정. model_data = 점수를 매긴 cross-encoder."""
    if base == "hybrid":
        return load_candidates(split, queries, debug, DEPTH), None
    source = rerank_source(debug)
    cand_rows, cand_scores = load_candidates(split, queries, debug, max(KS))   # 점수 파일은 dev 300개, test K개
    how = (f"python -m scripts.rerank_{'train --data' if split == 'dev' else 'predict --model'} {model_data} "
           f"--layout {source['layout']}" + (" --debug" if debug else ""))
    ce, _ = load_scores(require(score_path(source["layout"], model_data, split, debug), how),
                        [q["query_id"] for q in queries], cand_rows)
    k = source["K"]
    return fuse_rerank_run(cand_rows[:, :k], cand_scores[:, :k], ce[:, :k], source["alpha"]), source


def strength_hits(run: Run, demand: np.ndarray, gold: np.ndarray, strengths=STRENGTHS) -> np.ndarray:
    """세기마다 질의별로 정답이 상위 10 안인지 [세기 수 × 질의 수]."""
    return np.array([(apply_demand(*run, demand, s)[0][:, :TOP_K] == gold[:, None]).any(axis=1) for s in strengths])


def plateau(r10s) -> tuple[int, int, int]:
    """최고점에서 양쪽으로 이어진, 최고점과 0.005 미만 차이인 구간 → (왼쪽 끝, 가운데, 오른쪽 끝) 번호."""
    low = high = int(np.argmax(r10s))
    near = [not clears_min_gain(max(r10s) - r) for r in r10s]
    while low > 0 and near[low - 1]:
        low -= 1
    while high < len(near) - 1 and near[high + 1]:
        high += 1
    return low, (low + high) // 2, high


def split_half(hits: np.ndarray, rounds: int = 200) -> dict[str, float]:
    """세기를 고른 질의로 채점하면 낙관적이므로: 질의 절반에서 고르고 나머지 절반에서 이득(세기 0 대비)을 잰다."""
    rng = np.random.default_rng(SEED)
    gains = []
    for _ in range(rounds):
        order = rng.permutation(hits.shape[1])
        choose, measure = np.array_split(order, 2)
        _, middle, _ = plateau(hits[:, choose].mean(axis=1))
        gains.append(hits[middle, measure].mean() - hits[0, measure].mean())
    return {"mean": float(np.mean(gains)), "low5": float(np.quantile(gains, 0.05))}


def check_problems(base: str, zero_r10: float, base_r10: float, recorded: float | None) -> list[str]:
    """검산. 빈 목록 = 통과."""
    problems = []
    if zero_r10 != base_r10:
        problems.append(f"① {base}: 세기 0의 R@10 {zero_r10:.4f} ≠ 보정 전 {base_r10:.4f}")
    if recorded is not None and base_r10 != recorded:
        problems.append(f"② {base}: R@10 {base_r10:.4f} ≠ rerank_choice.json 기록 {recorded:.4f} → 다른 실행의 파일이 섞임")
    return problems


def main() -> None:
    p = argparse.ArgumentParser(description="일대일 보정 세기 고르기")
    p.add_argument("--base", nargs="+", choices=BASES, default=list(BASES), help="보정할 순위표")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    for base in args.base:   # 중간에 멈추면 예전 세기가 남아 test에 쓰이지 않게 먼저 지운다
        strength_path(base, args.debug).unlink(missing_ok=True)
        table_path(base, args.debug).unlink(missing_ok=True)
    catalog, trainpart, dev, _ = load_splits(args.debug)
    gold = gold_rows(dev, [item["item_id"] for item in catalog])
    demand = load_demand("dev", {"dev": dev, "trainpart": trainpart}, len(catalog), args.debug)
    print(f"인기: {DEMAND_BM25}, 질의 {len(dev) + len(trainpart):,}건 투표 → 평균 {demand.mean():.2f}, "
          f"중앙값 {np.median(demand):.2f}, 최대 {demand.max():.1f}")

    for base in args.base:
        run, source = load_base(base, "dev", dev, args.debug)
        hits = strength_hits(run, demand, gold)
        r10s = hits.mean(axis=1).tolist()
        before = recall_at_k_rows(run[0], gold, TOP_K)
        problems = check_problems(base, r10s[0], before, source["recall@10"] if source else None)
        if problems:
            raise SystemExit("\n".join(["검산 실패 → 선택 파일을 쓰지 않고 멈춤", *problems]))
        low, middle, high = plateau(r10s)
        gained, lost = int((hits[middle] & ~hits[0]).sum()), int((hits[0] & ~hits[middle]).sum())
        gain = r10s[middle] - r10s[0]
        se = float((hits[middle].astype(float) - hits[0]).std() / np.sqrt(len(dev)))
        half = split_half(hits)

        print(f"\n[{base}] 검산 통과, 보정 전 R@10 {before:.4f}" + (f" ({source})" if source else ""))
        for i, (s, r10) in enumerate(zip(STRENGTHS, r10s)):
            mark = " ← 고름" if i == middle else " (좋은 구간)" if low <= i <= high else ""
            print(f"  세기 {s:.2f}  R@10 {r10:.4f} ({r10 - r10s[0]:+.4f}){mark}")
        if high == len(STRENGTHS) - 1:
            print("  주의: 좋은 구간이 격자 오른쪽 끝에 닿음 → STRENGTHS를 늘려 다시 볼 것")
        adopt = clears_min_gain(gain)
        print(f"  → 세기 {STRENGTHS[middle]}: R@10 {before:.4f} → {r10s[middle]:.4f} ({gain:+.4f}, 표준오차 {se:.4f}), "
              f"10위 밖→안 {gained}건, 안→밖 {lost}건")
        print(f"  반반 검증: 평균 {half['mean']:+.4f}, 하위 5% {half['low5']:+.4f} | dev 채택 기준(+0.005) {'통과' if adopt else '미달'}")

        table_path(base, args.debug).parent.mkdir(parents=True, exist_ok=True)
        with table_path(base, args.debug).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["strength", "recall@10", "gain"])
            writer.writerows([s, r10, round(r10 - r10s[0], 6)] for s, r10 in zip(STRENGTHS, r10s))
        save_json(strength_path(base, args.debug),
                  {"base": base, "source": source, "strength": STRENGTHS[middle],
                   "plateau": [STRENGTHS[low], STRENGTHS[high]], "best_strength": STRENGTHS[int(np.argmax(r10s))],
                   "recall@10_before": before, "recall@10": r10s[middle], "gain": gain, "gain_se": se,
                   "gained": gained, "lost": lost, "split_half": half, "adopt_on_dev": adopt,
                   "demand": {"bm25": DEMAND_BM25, "queries": len(dev) + len(trainpart), "temperature": TEMPERATURE,
                              "depth": DEPTH, "floor": FLOOR}})
        print(f"  저장: {strength_path(base, args.debug)}")


if __name__ == "__main__":
    main()
