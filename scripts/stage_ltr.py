"""[5] LightGBM LambdaMART로 모든 점수·feature 결합 → [6] (선택) dual-softmax.

LTR은 dev 2,000건으로만 학습한다: trainpart는 앞 단계 모델들이 이미 학습한 질의라 점수가 부풀려져 있다.
dev 점수는 5-fold out-of-fold로 계산하고, test·test_seen에는 dev 전체로 다시 학습한 모델을 쓴다.
test는 새 상품 목록(train 정답 제외), test_seen은 train 상품 목록(train 정답만)이다. 둘을 합치는 것은 stage_merge.
--runs로 쓸 결과를 바꿀 수 있다 (예: GPU 없이 --runs bm25).
저장: ltr_{dev,test,test_seen}.npz, final_{dev,test,test_seen}.npz
제출: ltr.csv, dual_softmax.csv, final.csv(새 상품 목록만), final_seen.csv(train 상품 목록만)
실행: python -m scripts.stage_ltr [--runs ...] [--debug]
"""
import itertools

import numpy as np

from src.features import build_features, item_text_info, labels
from src.ltr import cross_val_scores, feature_importance, fit_ranker
from src.pipeline import LTR_SPLITS, start_stage
from src.postprocess import dual_softmax
from src.runs import log_metric, rerank_run, run_recall


def main() -> None:
    stage, args = start_stage(__doc__, lambda p: p.add_argument(
        "--runs", nargs="+", help="feature로 쓸 결과 이름 (기본: config ltr.runs)"))
    cfg, data = stage.cfg, stage.data
    names = args.runs or cfg["ltr"]["runs"]
    cat_path = stage.cache_dir / "category.npz"
    if not cat_path.exists():
        raise FileNotFoundError(f"{cat_path} 없음: 먼저 python -m scripts.stage_category 를 실행하세요")
    cat = np.load(cat_path)
    items = item_text_info(data.catalog)

    cands, feats = {}, {}
    for s in LTR_SPLITS:
        cands[s] = stage.load("candidates", s)
        runs = {n: stage.load(n, s) for n in names}
        q_cat = cat["query_test" if s == "test_seen" else f"query_{s}"]  # test_seen은 test와 같은 질의
        feats[s], feat_names = build_features(cands[s], runs, data.queries[s], items,
                                              (q_cat, cat["item"], cat["top"]))
    n_dev, k = cands["dev"].item_idx.shape
    y = labels(cands["dev"], data.gold_idx["dev"])
    params = cfg["ltr"]["params"]

    oof = cross_val_scores(feats["dev"], y, n_dev, k, params, cfg["ltr"]["n_folds"])
    dev_run = rerank_run(cands["dev"], oof)
    stage.evaluate("ltr", dev_run)
    model = fit_ranker(feats["dev"], y, n_dev, k, params)
    print("feature 중요도(gain) 상위 10개:")
    for name, gain in feature_importance(model, feat_names)[:10]:
        print(f"  {name:24s} {gain:12.1f}")
    tests = ("test", "test_seen")
    test_scores = {s: model.predict(feats[s]).reshape(cands[s].item_idx.shape) for s in tests}
    test_runs = {s: rerank_run(cands[s], test_scores[s]) for s in tests}
    stage.save("ltr", "dev", dev_run)
    for s in tests:
        stage.save("ltr", s, test_runs[s])
    stage.submit("ltr", test_runs["test"])

    # [6] dual-softmax. τ·λ는 dev 질의끼리만 경쟁시켜 고른다 (효과를 낮게 잡는 쪽, 누출 없음).
    #     dev와 test 질의를 함께 넣으면 안 된다: test 후보 풀에는 train 상품(= dev 정답 포함)이 없어서
    #     dev 정답만 경쟁 벌점을 받지 않는 정보 누출이 생긴다 (해설서 §3 [6] 참고).
    #     test에는 실제 상황 그대로 test 질의 전체를 서로 경쟁시킨다.
    pp = cfg["postprocess"]
    gold = data.gold("dev")

    def apply(run, scores, tau, lam):
        return rerank_run(run, dual_softmax(run.item_idx, scores, tau, lam))

    base = run_recall(dev_run, data.item_ids, gold)
    best_recall, tau, lam = max((run_recall(apply(cands["dev"], oof, t, l), data.item_ids, gold), t, l)
                                for t, l in itertools.product(pp["grid"]["tau"], pp["grid"]["lam"]))
    print(f"dual-softmax (dev끼리 경쟁) 최고: tau={tau} lam={lam} → dev Recall@10 = {best_recall:.4f} "
          f"({best_recall - base:+.4f})")
    log_metric(stage.root / "metrics.json", "dual_softmax/dev_recall@10", best_recall)
    if pp["dual_softmax"] is True:  # config에 고정한 값 사용
        tau, lam = pp["tau"], pp["lam"]
    # test_seen(train 상품끼리)도 같은 τ·λ로 test 질의 전체를 서로 경쟁시킨다
    ds = {"dev": apply(cands["dev"], oof, tau, lam), **{s: apply(cands[s], test_scores[s], tau, lam) for s in tests}}
    stage.submit("dual_softmax", ds["test"])  # Kaggle에서 ltr.csv와 비교용

    use = best_recall - base >= pp["min_gain"] if pp["dual_softmax"] == "auto" else pp["dual_softmax"]
    print(f"최종 결과에 dual-softmax {'적용' if use else '미적용'} (설정: {pp['dual_softmax']})")
    final = ds if use else {"dev": dev_run, **test_runs}
    stage.evaluate("final", final["dev"])
    for s, run in final.items():
        stage.save("final", s, run)
    stage.submit("final", final["test"])            # 새 상품 목록만 (예전 최종 제출과 같은 방식)
    stage.submit("final_seen", final["test_seen"])  # train 상품 목록만: Kaggle 점수 ÷ π = 목록 안 Recall@10
    print("두 목록을 합친 최종 제출 파일은 python -m scripts.stage_merge 가 만든다")


if __name__ == "__main__":
    main()
