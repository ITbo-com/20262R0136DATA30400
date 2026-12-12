"""하이브리드 최종 합치기 (CPU, 스펙 7-2): 재순위화용 후보 파일 + Kaggle 제출 파일.

실행: python -m scripts.hybrid [--candidates-only] [--debug]   (약 5분)
먼저 옮겨 적은 상수를 outputs/metrics/hybrid_tune.csv와 대조해 검산하고, 어긋나면 파일을 쓰기 전에 멈춘다.
  --candidates-only : 후보 파일만 만든다. 검산과 비교용 Kaggle 파일은 건너뛴다 (run_all.sh용: 깨끗한 clone에는 튜닝 표가
                      없고, 다시 학습한 Dense로는 dev 점수가 조금 달라져 검산을 통과하지 못할 수 있다)
아래 상수는 scripts.hybrid_tune의 ③ 리뷰 IDF 판단, ④ 최종 선택을 사람이 옮겨 적는다 (처음 값 = 교과서 RRF).
결과:
  outputs/candidates/hybrid_<dev|test|trainpart>.npz   CANDIDATE_PARAMS로 질의마다 상위 300개 (rows, scores, query_ids)
                                             (trainpart = 재순위화 학습의 오답 후보, 재순위화 스펙 3절. 마지막에 쓴다)
  outputs/submissions/<이름>.csv              kaggle_settings()의 파일들 (모두 형식 검사)
                                             — 제출할 파일 = 이번 실행이 출력한 목록 (= hybrid.json의 kaggle; 폴더에 남은 예전 hybrid_alpha*.csv는 무시)
  outputs/metrics/hybrid.json                파일마다 설정, dev R@10·R@100, test 예측의 train 상품 비율,
                                             후보 깊이·후보 점검(dev·trainpart의 R@10, R@200, 정답이 상위 200 밖인 건수)
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np

from scripts.dense_train import load_splits, save_json
from scripts.hybrid_files import DENSE_RUN, candidate_path, run_path, tag
from scripts.hybrid_tune import (EVAL_TOP, final_choice, fuse_with, keep_review_idf, params_of, review_idf_gain,
                                 score_setting)
from src.evaluate import gold_rows, recall_at_k_rows
from src.retrieval import load_run, save_run
from src.submission import validate_submission, write_submission
from src.utils import OUTPUT_DIR, SEED, TOP_K, require, set_seed

# ↓ hybrid_tune 결과를 옮겨 적는다
# 12/11 SageMaker hybrid_tune (Dense dense_listwise_384): ③ 리뷰 IDF R@10 +0.0135, R@100 +0.0050 → 유지
STRONG_BM25 = "bm25plus"                                                        # ③ 제외면 "bm25_title3"
CANDIDATE_PARAMS = {"bm25": "bm25plus", "method": "cc", "k": None, "alpha": 0.6}  # ④ R@100 최고 0.9345 (R@10 0.6730) → 후보 파일
SUBMIT_PARAMS = {"bm25": "bm25plus", "method": "cc", "k": None, "alpha": 0.6}     # ④ R@10 최고 0.6730 (R@100 0.9345) → "+하이브리드" 행
# ↓ 고정
EQUAL_PARAMS = {"bm25": "bm25", "method": "rrf", "k": 60, "alpha": 0.5}   # 교과서 RRF (ablation 비교용)
CANDIDATE_DEPTH = 300   # 재순위화 깊이 K ∈ {100, 200, 300} + 학습 오답은 상위 200에서. 상위 100은 예전(깊이 100) 파일과 같다
NEG_DEPTH = 200         # 재순위화 학습 오답 범위 (src.train_rerank.RerankConfig.neg_depth와 같은 값) → 후보 점검용
ALPHA_STEPS = (-0.1, 0.1, 0.2)   # test에서는 full Dense가 train 상품을 봐서 더 강할 수 있다 → 큰 쪽을 더 본다


def alpha_variants(alpha: float) -> list[float]:
    """SUBMIT α 주변의 교차 확인용 α들 (0~1 밖은 뺀다)."""
    return [a for a in (round(alpha + step, 1) for step in ALPHA_STEPS) if 0 <= a <= 1]


def kaggle_settings(strong: str, candidate: dict, submit: dict) -> dict[str, dict | None]:
    """제출 파일 이름 → 합치기 설정 (None = 강화 BM25 단독). 결과가 같은 설정은 한 번만 (Kaggle 제출·보고서 줄 중복 방지)."""
    settings = {strong: None, "hybrid_equal": EQUAL_PARAMS, "hybrid": submit}
    extra = [("hybrid_cand", candidate)] + [(f"hybrid_alpha{a}", {**submit, "alpha": a}) for a in alpha_variants(submit["alpha"])]
    for name, params in extra:
        same_as_strong = params["alpha"] == 0 and params["bm25"] == strong   # α = 0 → 강화 BM25 단독 파일과 같음
        same_as_dense = params["alpha"] == 1                                 # α = 1 → Dense 단독 (Dense 단계에서 이미 제출)
        if params not in settings.values() and not same_as_strong and not same_as_dense:
            settings[name] = params
    return settings


def train_item_share(rows: np.ndarray, is_train: np.ndarray) -> dict[str, float]:
    """test 예측의 train 상품 비율 (test 정답은 약 49%가 train 상품): 상위 10개 중, 1등 중."""
    return {"train_share_top10": float(is_train[rows[:, :TOP_K]].mean()),
            "train_share_top1": float(is_train[rows[:, 0]].mean())}


def candidate_stats(rows: np.ndarray, gold: np.ndarray, neg_depth: int = NEG_DEPTH) -> dict:
    """후보 파일 점검: R@10, R@<neg_depth>, 정답이 상위 neg_depth 밖인 질의 수.

    trainpart 후보는 Dense가 학습 때 본 질의라 정답이 위에 몰린다 (부풀림 정도 기록용).
    정답이 범위 밖이어도 학습 그룹에는 정답을 직접 넣으므로 학습은 문제없다.
    """
    if rows.shape[1] < neg_depth:
        raise ValueError(f"후보 깊이 {rows.shape[1]} < neg_depth {neg_depth}: 상위 {neg_depth} 통계를 낼 수 없음")
    inside = (rows[:, :neg_depth] == gold[:, None]).any(axis=1)
    return {"recall@10": recall_at_k_rows(rows, gold, 10), f"recall@{neg_depth}": float(inside.mean()),
            f"outside_top{neg_depth}": int((~inside).sum())}


def write_kaggle(name: str, rows: np.ndarray, test: list[dict], item_id_list: list[str]) -> Path:
    """상위 10개 행 번호 → item_id → outputs/submissions/<name>.csv → 형식 검사."""
    test_ids = [q["query_id"] for q in test]
    preds = {qid: [item_id_list[i] for i in row[:TOP_K]] for qid, row in zip(test_ids, rows)}
    path = OUTPUT_DIR / "submissions" / f"{name}.csv"
    # 최종 경로에 바로 쓰면 도중에 죽거나 검사에 실패할 때 깨진 CSV가 제출 폴더에 남는다
    # → 같은 폴더의 임시 파일에 쓰고 검사까지 통과한 뒤에만 os.replace로 바꾼다 (실패하면 임시 파일을 지우고 예외를 올림)
    tmp = path.with_name(path.stem + ".partial.csv")
    try:
        write_submission(preds, test_ids, tmp)
        validate_submission(tmp, test_ids, set(item_id_list))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def read_tune_table(path: Path) -> list[dict]:
    """hybrid_tune.csv → 표 (k 빈칸 = None, 숫자는 원래 타입으로 되돌린다)."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        return [{"dense": r["dense"], "bm25": r["bm25"], "method": r["method"],
                 "k": int(r["k"]) if r["k"] else None, "alpha": float(r["alpha"]),
                 "recall@10": float(r["recall@10"]), "recall@100": float(r["recall@100"])}
                for r in csv.DictReader(f)]


def copy_problems(table: list[dict], dense: str, strong: str, candidate: dict, submit: dict,
                  dev_scores: dict[str, tuple[float, float]]) -> list[str]:
    """옮겨 적은 상수 검산. 빈 목록 = 통과.

    1) 튜닝 표의 Dense = DENSE_RUN  2) 상수 = 표로 다시 계산한 ③·④
    3) 지금 순위표로 다시 잰 dev 점수 = 표의 점수 (결과가 결정적이므로 정확히 같아야 한다; 다르면 순위표가 튜닝 때와 다름)
    """
    problems = []
    tuned = sorted({r["dense"] for r in table})
    if tuned != [dense]:
        problems.append(f"튜닝 표의 Dense {tuned} ≠ DENSE_RUN {dense!r}")
    keep = keep_review_idf(review_idf_gain(table))
    best_cand, best_submit = final_choice(table, keep)
    expected = {"STRONG_BM25": ("bm25plus" if keep else "bm25_title3", strong),
                "CANDIDATE_PARAMS": (params_of(best_cand), candidate),
                "SUBMIT_PARAMS": (params_of(best_submit), submit)}
    for name, (want, copied) in expected.items():
        if want != copied:
            problems.append(f"{name} = {copied} 인데 튜닝 결과는 {want}")
    for name, params in (("CANDIDATE_PARAMS", candidate), ("SUBMIT_PARAMS", submit)):
        row = next((r for r in table if params_of(r) == params), None)
        if row is not None and (row["recall@10"], row["recall@100"]) != dev_scores[name]:
            problems.append(f"{name}의 dev 점수 {dev_scores[name]} ≠ 튜닝 표 {(row['recall@10'], row['recall@100'])} "
                            "→ 순위표가 튜닝 때와 다름 (make_runs·hybrid_tune 다시)")
    return problems


def check_constants(dev_runs: dict, gold: np.ndarray, n_items: int, debug: bool) -> None:
    """옮겨 적은 상수를 튜닝 표와 대조한다. 어긋나면 아무 파일도 쓰기 전에 멈춘다 (--debug에서는 경고만)."""
    tune_path = require(OUTPUT_DIR / "metrics" / f"{tag('hybrid_tune', debug)}.csv",
                        "python -m scripts.hybrid_tune" + (" --debug" if debug else ""))
    dev_scores = {}
    for name, params in (("CANDIDATE_PARAMS", CANDIDATE_PARAMS), ("SUBMIT_PARAMS", SUBMIT_PARAMS)):
        r = score_setting(params, dev_runs, DENSE_RUN, gold, n_items)
        dev_scores[name] = (r["recall@10"], r["recall@100"])
    problems = copy_problems(read_tune_table(tune_path), DENSE_RUN, STRONG_BM25, CANDIDATE_PARAMS, SUBMIT_PARAMS, dev_scores)
    for problem in problems:
        print(f"주의: {problem}")
    if problems and not debug:
        raise SystemExit("hybrid_tune의 ③·④와 hybrid.py 상수가 맞지 않아 멈춤 (--debug에서는 경고만)")
    if not problems:
        print("검산 통과: hybrid.py 상수 = hybrid_tune ③·④, dev 점수도 튜닝 표와 같음")


def run_names(settings: dict[str, dict | None]) -> set[str]:
    """후보 파일과 settings의 파일들을 만들 때 필요한 순위표 이름 (None = 강화 BM25 단독)."""
    return {DENSE_RUN, CANDIDATE_PARAMS["bm25"], *(STRONG_BM25 if s is None else s["bm25"] for s in settings.values())}


def top_rows(params: dict | None, split_runs: dict, top: int, n_items: int) -> np.ndarray:
    """설정 → 질의마다 상위 top개 행 번호. None = 강화 BM25 단독 (순위표 앞부분 그대로)."""
    if params is None:
        return split_runs[STRONG_BM25][0][:, :top]
    return fuse_with(params, split_runs, DENSE_RUN, top, n_items)[0]


def main() -> None:
    p = argparse.ArgumentParser(description="하이브리드 최종 합치기")
    p.add_argument("--candidates-only", action="store_true",
                   help="후보 파일만: 튜닝 표 검산과 비교용 Kaggle 파일을 건너뜀 (run_all.sh용)")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    catalog, trainpart, dev, test = load_splits(args.debug)
    item_id_list = [item["item_id"] for item in catalog]
    n_items = len(catalog)
    queries = {"dev": dev, "test": test}
    settings = {} if args.candidates_only else kaggle_settings(STRONG_BM25, CANDIDATE_PARAMS, SUBMIT_PARAMS)
    for label, params in (("CANDIDATE_PARAMS", CANDIDATE_PARAMS), ("SUBMIT_PARAMS", SUBMIT_PARAMS)):
        if params["alpha"] in (0.0, 1.0):
            print(f"주의: {label}는 α = {params['alpha']} → 단독 검색기 (하이브리드 아님)")
    names = run_names(settings)
    hint = "python -m scripts.make_runs" + (" --debug" if args.debug else "")
    runs = {split: {name: load_run(require(run_path(tag(name, args.debug), split), hint),
                                   [q["query_id"] for q in qs]) for name in names}
            for split, qs in queries.items()}
    # trainpart: 후보에 쓰는 두 순위표만 (make_runs --trainpart-only로도 만들 수 있다)
    debug_flag = " --debug" if args.debug else ""
    trainpart_hint = (f"python -m scripts.make_runs --trainpart-only{debug_flag}  (trainpart 질의 벡터가 없으면 먼저 "
                      f"python -m scripts.dense_encode --skip-existing{debug_flag})")
    runs["trainpart"] = {name: load_run(require(run_path(tag(name, args.debug), "trainpart"), trainpart_hint),
                                        [q["query_id"] for q in trainpart])
                         for name in (DENSE_RUN, CANDIDATE_PARAMS["bm25"])}
    gold = gold_rows(dev, item_id_list)
    is_train = np.zeros(n_items, dtype=bool)
    is_train[gold_rows(trainpart + dev, item_id_list)] = True   # train 20,000건의 정답 상품

    # 0) 옮겨 적은 상수 검산 (어긋나면 아무 파일도 쓰기 전에 멈춘다)
    if not args.candidates_only:
        check_constants(runs["dev"], gold, n_items, args.debug)

    # 1) 후보 파일: 다음 단계(cross-encoder 재순위화, LTR)의 입력. trainpart를 마지막에 쓴다
    #    → hybrid_trainpart.npz가 있으면 dev·test도 깊이 300으로 다시 만들어진 것 (scripts/rerank_dev.sh가 준비 단계를 건너뛰는 기준)
    # 중간에 멈추면 "준비 끝" 표시(trainpart 후보)가 남지 않게 먼저 지운다
    candidate_path("trainpart", args.debug).unlink(missing_ok=True)
    candidates = {}
    for split, qs in (*queries.items(), ("trainpart", trainpart)):
        rows, scores = fuse_with(CANDIDATE_PARAMS, runs[split], DENSE_RUN, CANDIDATE_DEPTH, n_items)
        save_run(candidate_path(split, args.debug), rows, scores, [q["query_id"] for q in qs])
        if split != "test":
            candidates[split] = candidate_stats(rows, gold_rows(qs, item_id_list))
    print(f"후보 파일 저장: {candidate_path('dev', args.debug).parent} (깊이 {CANDIDATE_DEPTH}, {CANDIDATE_PARAMS})")
    for split, c in candidates.items():
        note = " — Dense가 학습 때 본 질의라 부풀려짐" if split == "trainpart" else ""
        print(f"  {split:9s} R@10 {c['recall@10']:.4f}, R@{NEG_DEPTH} {c[f'recall@{NEG_DEPTH}']:.4f}, "
              f"정답이 상위 {NEG_DEPTH} 밖 {c[f'outside_top{NEG_DEPTH}']:,}건{note}")
    if args.candidates_only:
        return

    # 2) Kaggle 파일
    report = {}
    for name, params in settings.items():
        dev_rows = top_rows(params, runs["dev"], EVAL_TOP, n_items)
        test_rows = top_rows(params, runs["test"], TOP_K, n_items)
        path = write_kaggle(tag(name, args.debug), test_rows, test, item_id_list)
        r = report[name] = {"params": params, "file": str(path),
                            "dev_recall@10": recall_at_k_rows(dev_rows, gold, 10),
                            "dev_recall@100": recall_at_k_rows(dev_rows, gold, 100),
                            **train_item_share(test_rows, is_train)}
        print(f"  {path.name:28s} dev R@10 {r['dev_recall@10']:.4f}, R@100 {r['dev_recall@100']:.4f} | "
              f"test train 상품 비율: 상위10 {r['train_share_top10']:.3f}, 1등 {r['train_share_top1']:.3f}")
    save_json(OUTPUT_DIR / "metrics" / f"{tag('hybrid', args.debug)}.json",
              {"dense_run": DENSE_RUN, "candidate_params": CANDIDATE_PARAMS, "candidate_depth": CANDIDATE_DEPTH,
               "candidates": candidates, "kaggle": report})


if __name__ == "__main__":
    main()
