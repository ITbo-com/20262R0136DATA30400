"""[5] LightGBM LambdaMART로 모든 점수·feature 결합 → [6] (선택) dual-softmax → 최종 제출 파일.

LTR은 dev 2,000건으로만 학습한다: trainpart는 앞 단계 모델들이 이미 학습한 질의라 점수가 부풀려져 있다.
dev 점수는 5-fold out-of-fold로 계산하고, test에는 dev 전체로 다시 학습한 모델을 쓴다.
--runs로 쓸 결과를 바꿀 수 있다 (예: GPU 없이 --runs bm25).
저장: ltr_{dev,test}.npz, final_{dev,test}.npz / 제출: ltr.csv, final.csv, 2022100114_final.csv
실행: python -m scripts.stage_ltr [--runs ...] [--debug]
"""
import itertools
import shutil

import numpy as np

from src.features import build_features, item_text_info, labels
from src.ltr import cross_val_scores, feature_importance, fit_ranker
from src.pipeline import start_stage
from src.postprocess import dual_softmax
from src.runs import log_metric, rerank_run, run_recall
from src.submission import validate_submission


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
    for s in ("dev", "test"):
        cands[s] = stage.load("candidates", s)
        runs = {n: stage.load(n, s) for n in names}
        feats[s], feat_names = build_features(cands[s], runs, data.queries[s], items,
                                              (cat[f"query_{s}"], cat["item"], cat["top"]))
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
    test_scores = model.predict(feats["test"]).reshape(-1, k)
    test_run = rerank_run(cands["test"], test_scores)
    stage.save("ltr", "dev", dev_run)
    stage.save("ltr", "test", test_run)
    stage.submit("ltr", test_run)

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
    ds_dev, ds_test = apply(cands["dev"], oof, tau, lam), apply(cands["test"], test_scores, tau, lam)
    stage.submit("dual_softmax", ds_test)  # Kaggle에서 ltr.csv와 비교용

    use = best_recall - base >= pp["min_gain"] if pp["dual_softmax"] == "auto" else pp["dual_softmax"]
    print(f"최종 제출에 dual-softmax {'적용' if use else '미적용'} (설정: {pp['dual_softmax']})")
    final_dev, final_test = (ds_dev, ds_test) if use else (dev_run, test_run)
    stage.evaluate("final", final_dev)
    stage.save("final", "dev", final_dev)
    stage.save("final", "test", final_test)
    path = stage.submit("final", final_test)
    shutil.copyfile(path, stage.final_path)
    validate_submission(stage.final_path, data.query_ids("test"), set(data.item_ids))
    print(f"최종 제출 파일: {stage.final_path}")


if __name__ == "__main__":
    main()
