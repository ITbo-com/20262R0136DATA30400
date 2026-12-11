"""재순위화 test 예측 + Kaggle 파일 (GPU, 재순위화 스펙 8절).

K, α는 outputs/metrics/rerank_choice.json(rerank_tune 결과)에서 읽는다 (사람이 옮겨 적지 않음).
실행: python -m scripts.rerank_predict --layout joint|single --model trainpart|full [--score-batch N] [--debug]
결과:
  outputs/rerank/rerank_<방식>_<모델>_test.npz       test 후보 상위 K 점수 (LTR feature용)
  outputs/submissions/rerank_<방식>[_full].csv        α = 1 (cross-encoder만) → 보고서 "LTR 파인튜닝" 행
  outputs/submissions/rerank_<방식>[_full]_fused.csv  고른 α (α가 0이나 1이면 다른 파일과 같아서 만들지 않음)
  outputs/metrics/rerank_predict_<방식>_<모델>.json   파일 목록, K, α, 분, 초당 입력 수, test 예측의 train 상품 비율
"""
import argparse
import json
import time

import numpy as np

from scripts.dense_train import device_name, load_splits, save_json
from scripts.hybrid import train_item_share, write_kaggle
from scripts.rerank_files import (choice_path, load_candidates, make_config, model_dir, predict_metrics_path,
                                  score_path, submission_name)
from src.dense import special_ids, tokenize_reviews
from src.evaluate import gold_rows
from src.rerank import LAYOUTS, fuse_rerank, item_tokens, load_reranker, save_scores, score_candidates
from src.utils import OUTPUT_DIR, SEED, require, set_seed


def kaggle_alphas(alpha: float) -> dict[bool, float]:
    """만들 Kaggle 파일 {fused 여부: α}. α = 1 파일은 항상.
    고른 α가 1이면 그 파일과 같고, 0이면 하이브리드 파일(이미 제출)과 같으므로 fused 파일은 0 < α < 1일 때만."""
    out = {False: 1.0}
    if 0 < alpha < 1:
        out[True] = alpha
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="재순위화 test 예측 + Kaggle 파일")
    p.add_argument("--layout", choices=LAYOUTS, required=True)
    p.add_argument("--model", choices=("trainpart", "full"), required=True)
    p.add_argument("--score-batch", type=int, default=256, help="채점 배치 크기 (결과는 같고 속도·메모리만 다름)")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    device = device_name()
    debug_flag = " --debug" if args.debug else ""
    choice = json.loads(require(choice_path(args.debug), "python -m scripts.rerank_tune" + debug_flag).read_text(encoding="utf-8"))
    k, alpha = choice["layouts"][args.layout]["K"], choice["layouts"][args.layout]["alpha"]
    cfg = make_config(args.layout, args.debug)
    catalog, trainpart, dev, test = load_splits(args.debug)
    id_list = [item["item_id"] for item in catalog]
    cand_rows, cand_scores = load_candidates("test", test, args.debug, k)
    src = require(model_dir(args.layout, args.model, args.debug),
                  f"python -m scripts.rerank_train --layout {args.layout} --data {args.model}" + debug_flag)
    print(f"[rerank_{args.layout}] {args.model} 모델, test {len(test):,}건 × 후보 {k}개, α = {alpha}, device={device}")

    tokenizer, model = load_reranker(str(src), device)
    special, pad = special_ids(tokenizer), tokenizer.pad_token_id
    # 토큰화는 타이머 밖에서 (inputs_per_second가 채점 시간만 재도록)
    test_reviews = tokenize_reviews(tokenizer, test)
    items = item_tokens(tokenizer, catalog, cfg.max_len)
    # 채점을 실제로 시작하면 예전 기록은 무효 → 완료 표시를 먼저 지운다 (중간에 죽어도 '끝난 단계'로 착각하지 않게)
    predict_metrics_path(args.layout, args.model, args.debug).unlink(missing_ok=True)
    for fused in (False, True):   # 이번 α로 다시 만들지 않는 예전 파일(예: 예전 fused)이 제출 목록에 섞이지 않게
        (OUTPUT_DIR / "submissions" / f"{submission_name(args.layout, args.model, fused, args.debug)}.csv").unlink(missing_ok=True)
    start = time.time()
    scores, review_scores = score_candidates(model, test_reviews, items,
                                             cand_rows, cfg.layout, special, cfg.max_len, cfg.review_share,
                                             args.score_batch, device, pad)
    seconds = time.time() - start
    test_ids = [q["query_id"] for q in test]
    save_scores(score_path(args.layout, args.model, "test", args.debug), cand_rows, scores, test_ids, review_scores)

    is_train = np.zeros(len(catalog), dtype=bool)
    is_train[gold_rows(trainpart + dev, id_list)] = True   # train 20,000건의 정답 상품
    files = {}
    for fused, a in kaggle_alphas(alpha).items():
        ranked = fuse_rerank(cand_rows, cand_scores, scores, a)
        name = submission_name(args.layout, args.model, fused, args.debug)
        path = write_kaggle(name, ranked, test, id_list)
        files[name] = {"alpha": a, "file": str(path), **train_item_share(ranked, is_train)}
        print(f"  {path.name:32s} α={a} | test train 상품 비율: 상위10 {files[name]['train_share_top10']:.3f}, "
              f"1등 {files[name]['train_share_top1']:.3f}")
    per_pair = 1 if review_scores is None else review_scores.shape[2]
    out = {"layout": args.layout, "model": args.model, "K": k, "alpha": alpha, "minutes": round(seconds / 60, 1),
           "inputs_per_second": round(cand_rows.size * per_pair / seconds, 1), "files": files}
    save_json(predict_metrics_path(args.layout, args.model, args.debug), out)
    print(f"[rerank_{args.layout}] 채점 {out['minutes']}분 (초당 입력 {out['inputs_per_second']:,.0f}개) → "
          f"{predict_metrics_path(args.layout, args.model, args.debug)}")


if __name__ == "__main__":
    main()
