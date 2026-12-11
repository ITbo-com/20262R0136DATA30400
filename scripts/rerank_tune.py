"""재순위화 dev 조정 (CPU, 재순위화 스펙 7절): 방식마다 K × α 33개 → K, α → 두 방식 비교 → rerank_choice.json.

  점수 = (1 − α) × 하이브리드 + α × cross-encoder (질의마다 상위 K 안에서 min-max). α = 1 → cross-encoder만
  K: 그 방식의 최고 R@10과 0.005 이내인 가장 작은 K (test 비용이 K에 비례)
  α: 고른 K에서 R@10 최고 (동점이면 큰 α)
  방식: 리뷰 하나씩(single)이 합쳐 읽기(joint)보다 R@10이 0.005 이상 높을 때만 single
  검산 (틀리면 아무 파일도 쓰지 않고 멈춤): ① α = 0 = 하이브리드 상위 10  ② K = 100·α = 1 = rerank_train이 다시 잰 값
실행: python -m scripts.rerank_tune [--debug]   (CPU 1분 안쪽)
결과: outputs/metrics/rerank_tune.csv (66줄), outputs/metrics/rerank_choice.json (실행 2 예상 시간·원 포함) + 화면
"""
import argparse
import csv
import json

from scripts.dense_summary import clears_min_gain
from scripts.dense_train import load_splits, save_json
from scripts.recall_curve import TEST_QUERIES
from scripts.rerank_files import (EPOCH_K, KS, choice_path, load_candidates, predict_metrics_path, score_path,
                                  train_metrics_path, tune_path)
from src.evaluate import gold_rows, recall_at_k_rows
from src.rerank import LAYOUTS, fuse_rerank, load_scores
from src.utils import SEED, require, set_seed

ALPHAS = tuple(i / 10 for i in range(11))   # cross-encoder 비중 0, 0.1, ..., 1
KRW_PER_HOUR = 2125                          # SageMaker ml.g6.2xlarge 실행 중 시간당 (디스크 포함)


def tune_table(cand_rows, cand_scores, ce: dict, gold, ks=KS, alphas=ALPHAS) -> list[dict]:
    """방식 × K × α → dev R@10 표. ce = {방식: dev 후보 상위 max(ks)의 cross-encoder 점수}."""
    table = []
    for layout, scores in ce.items():
        for k in ks:
            for alpha in alphas:
                rows = fuse_rerank(cand_rows[:, :k], cand_scores[:, :k], scores[:, :k], alpha)
                table.append({"layout": layout, "K": k, "alpha": alpha, "recall@10": recall_at_k_rows(rows, gold, 10)})
    return table


def choose(rows: list[dict]) -> dict:
    """한 방식의 표 → 고른 줄. K = 최고 R@10과 0.005 이내인 가장 작은 K, α = 그 K에서 R@10 최고 (동점이면 큰 α)."""
    top = max(r["recall@10"] for r in rows)
    best_at = {k: max(r["recall@10"] for r in rows if r["K"] == k) for k in {r["K"] for r in rows}}
    k = min(k for k, r10 in best_at.items() if not clears_min_gain(top - r10))
    return max((r for r in rows if r["K"] == k), key=lambda r: (r["recall@10"], r["alpha"]))


def pick_winner(chosen: dict[str, dict]) -> str:
    """single이 joint보다 R@10이 0.005 이상 높을 때만 single (계산이 약 3.65배라 확실한 이득이 있어야 한다)."""
    return "single" if clears_min_gain(chosen["single"]["recall@10"] - chosen["joint"]["recall@10"]) else "joint"


def check_problems(table: list[dict], hybrid_r10: float, rescored: dict[str, float]) -> list[str]:
    """검산. 빈 목록 = 통과.

    ① 모든 K에서 α = 0 줄 = 하이브리드 상위 10 (합치기 코드가 맞는지)
    ② K = EPOCH_K, α = 1 줄 = rerank_train이 점수 파일로 다시 잰 값 (점수 파일과 기록이 같은 실행에서 나왔는지)
    """
    problems = []
    for r in table:
        if r["alpha"] == 0.0 and r["recall@10"] != hybrid_r10:
            problems.append(f"① {r['layout']} K={r['K']} α=0 R@10 {r['recall@10']:.4f} ≠ 하이브리드 {hybrid_r10:.4f}")
        if r["K"] == EPOCH_K and r["alpha"] == 1.0 and r["recall@10"] != rescored[r["layout"]]:
            problems.append(f"② {r['layout']} K={EPOCH_K} α=1 R@10 {r['recall@10']:.4f} ≠ rerank_train 기록 "
                            f"{rescored[r['layout']]:.4f} → 점수 파일과 기록이 다른 실행에서 나옴")
    return problems


def run2_estimate(chosen: dict[str, dict], metrics: dict[str, dict], winner: str, n_test: int = TEST_QUERIES) -> dict:
    """실행 2 예상 시간(시간)·원.

    test 채점 = test 질의 × K × 쌍당 입력 수 ÷ 실측 초당 입력 수 (trainpart 모델, full 모델 각각)
    full 학습 = trainpart 순수 학습 시간 × (train 20,000 / 18,000) × (최고 epoch / 학습 epoch)
    """
    def test_hours(layout: str) -> float:
        m = metrics[layout]
        return n_test * chosen[layout]["K"] * m["inputs_per_pair"] / m["inputs_per_second"] / 3600

    m = metrics[winner]
    loser = next(layout for layout in LAYOUTS if layout != winner)
    hours = {"winner_test_trainpart": test_hours(winner),
             "winner_full_train": m["train_minutes"] / 60 * (m["n_train"] + m["n_dev"]) / m["n_train"]
                                  * m["best_epoch"] / m["config"]["epochs"],
             "winner_test_full": test_hours(winner),
             "loser_test_trainpart": test_hours(loser)}
    total = sum(hours.values())
    skip = total - hours["loser_test_trainpart"]
    return {"hours": {key: round(value, 2) for key, value in hours.items()},
            "total_hours": round(total, 2), "total_krw": round(total * KRW_PER_HOUR),
            "skip_loser_hours": round(skip, 2), "skip_loser_krw": round(skip * KRW_PER_HOUR)}


def changed_layouts(old: dict | None, new: dict) -> list[str]:
    """예전 선택(choice["layouts"]) → K나 α가 바뀐(또는 예전 선택이 없는) 방식. 그 방식의 test 예측은 다시 해야 한다."""
    return [layout for layout, c in new.items()
            if old is None or layout not in old or (old[layout]["K"], old[layout]["alpha"]) != (c["K"], c["alpha"])]


def main() -> None:
    p = argparse.ArgumentParser(description="재순위화 dev 조정")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    # 예전 선택이 남아 있으면 검산이 실패해도 rerank_test.sh가 그 낡은 K·α로 GPU를 쓴다 → 먼저 지운다
    old_path = choice_path(args.debug)
    old_layouts = json.loads(old_path.read_text(encoding="utf-8"))["layouts"] if old_path.exists() else None
    old_path.unlink(missing_ok=True)
    tune_path(args.debug).unlink(missing_ok=True)
    catalog, _, dev, test = load_splits(args.debug)
    gold = gold_rows(dev, [item["item_id"] for item in catalog])
    dev_ids = [q["query_id"] for q in dev]
    cand_rows, cand_scores = load_candidates("dev", dev, args.debug, max(KS))
    metrics, ce = {}, {}
    for layout in LAYOUTS:
        how = f"python -m scripts.rerank_train --layout {layout} --data trainpart" + (" --debug" if args.debug else "")
        metrics[layout] = json.loads(require(train_metrics_path(layout, "trainpart", args.debug), how).read_text(encoding="utf-8"))
        ce[layout], _ = load_scores(require(score_path(layout, "trainpart", "dev", args.debug), how), dev_ids, cand_rows)

    table = tune_table(cand_rows, cand_scores, ce, gold)
    hybrid_r10 = recall_at_k_rows(cand_rows, gold, 10)
    problems = check_problems(table, hybrid_r10, {layout: metrics[layout]["rescored_recall@10"] for layout in LAYOUTS})
    for problem in problems:
        print(f"검산 실패: {problem}")
    if problems:
        raise SystemExit("검산 실패 → 아무 파일도 쓰지 않고 멈춤")
    print(f"검산 통과: α = 0 = 하이브리드 R@10 {hybrid_r10:.4f}, K = {EPOCH_K}·α = 1 = rerank_train 기록")

    path = tune_path(args.debug)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"표 저장: {path} ({len(table)}줄)")

    chosen = {}
    for layout in LAYOUTS:
        mine = [r for r in table if r["layout"] == layout]
        chosen[layout] = choose(mine)
        print(f"[{layout}] 최고 epoch {metrics[layout]['best_epoch']}, 초당 입력 {metrics[layout]['inputs_per_second']:,.0f}개")
        for k in KS:
            at_k = [r for r in mine if r["K"] == k]
            best = max(at_k, key=lambda r: (r["recall@10"], r["alpha"]))
            alone = next(r for r in at_k if r["alpha"] == 1.0)
            print(f"  K={k}: cross-encoder만 R@10 {alone['recall@10']:.4f} | 최고 α={best['alpha']} R@10 {best['recall@10']:.4f}")
        c = chosen[layout]
        print(f"  → 고름: K={c['K']}, α={c['alpha']} (R@10 {c['recall@10']:.4f})")
    winner = pick_winner(chosen)
    gap = chosen["single"]["recall@10"] - chosen["joint"]["recall@10"]
    print(f"하이브리드(재순위화 전) R@10 {hybrid_r10:.4f}")
    print(f"승자: {winner} (single − joint = {gap:+.4f}, 기준 0.005)")
    best = {layout: max(r["recall@10"] for r in table if r["layout"] == layout) for layout in LAYOUTS}
    print(f"  (참고: 각 방식 최고점끼리 single − joint = {best['single'] - best['joint']:+.4f}; 승자는 고른 K·α끼리 비교)")

    estimate = run2_estimate(chosen, metrics, winner, n_test=len(test))
    print(f"실행 2 예상: {estimate['total_hours']}시간 ≈ {estimate['total_krw']:,}원 "
          f"(--skip-loser면 {estimate['skip_loser_hours']}시간 ≈ {estimate['skip_loser_krw']:,}원) {estimate['hours']}")
    layouts = {}
    for layout, c in chosen.items():
        alone = next(r for r in table if r["layout"] == layout and r["K"] == c["K"] and r["alpha"] == 1.0)
        layouts[layout] = {"K": c["K"], "alpha": c["alpha"], "recall@10": c["recall@10"],
                           "recall@10_alpha1": alone["recall@10"], "best_epoch": metrics[layout]["best_epoch"]}
    # K·α가 바뀐 방식의 test 예측은 옛 선택으로 만든 것 → 완료 표시를 지워 rerank_test.sh가 다시 하게 한다 (안 바뀌었으면 그대로)
    changed = changed_layouts(old_layouts, layouts)
    for layout in changed:
        for model_data in ("trainpart", "full"):
            predict_metrics_path(layout, model_data, args.debug).unlink(missing_ok=True)
    if changed:
        print(f"K·α가 바뀌어 test 예측 기록을 지움: {', '.join(changed)}")
    save_json(choice_path(args.debug), {"hybrid_recall@10": hybrid_r10, "winner": winner, "layouts": layouts,
                                        "best_gap_single_minus_joint": best["single"] - best["joint"],
                                        "run2_estimate": estimate})
    print(f"선택 저장: {choice_path(args.debug)} → rerank_predict가 읽는다")


if __name__ == "__main__":
    main()
