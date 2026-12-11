"""cross-encoder 재순위화 모델 학습 1회 (GPU, 재순위화 스펙 5·6절).

  --data trainpart : train 18,000건 학습 (오답 = trainpart 후보 상위 200) → epoch마다 dev 후보 상위 100을
                     cross-encoder만으로(α = 1) 다시 줄 세운 R@10 → 최고 epoch 모델 저장
                     → 그 모델로 dev 후보 상위 300 점수 파일 (rerank_tune이 K·α를 고르는 재료)
  --data full      : train 20,000건 (trainpart + dev, 오답 = 각자의 후보 상위 200), epoch 수 = trainpart 최고 epoch → 모델 저장
  --debug          : 작은 부분집합 + 짧은 입력으로 흐름만 확인 (결과 이름에 _debug)
실행 예:
  python -m scripts.rerank_train --layout joint --data trainpart
  python -m scripts.rerank_train --layout joint --data full      (epoch 수는 rerank_joint.json에서 읽음)
결과: outputs/models/rerank_<방식>_<data>/, outputs/rerank/rerank_<방식>_trainpart_dev.npz (trainpart만),
      outputs/metrics/rerank_<방식>.json (trainpart) | rerank_<방식>_full.json (full)
"""
import argparse
import json
import time
from dataclasses import asdict

import numpy as np
import torch

from scripts.dense_train import device_name, load_splits, save_json
from scripts.hybrid import candidate_stats
from scripts.rerank_files import (EPOCH_K, KS, MODEL_NAME, load_candidates, make_config, model_dir, score_path,
                                  stale_markers, train_metrics_path)
from src.dense import special_ids, tokenize_reviews
from src.evaluate import gold_rows, recall_at_k_rows
from src.rerank import LAYOUTS, fuse_rerank, item_tokens, load_reranker, save_scores, score_candidates
from src.train_rerank import train
from src.utils import SEED, require, set_seed


def full_epochs(layout: str, debug: bool) -> int:
    """full 모델의 epoch 수 = trainpart 실행의 dev 최고 epoch (rerank_<방식>.json)."""
    how = f"python -m scripts.rerank_train --layout {layout} --data trainpart" + (" --debug" if debug else "")
    path = require(train_metrics_path(layout, "trainpart", debug), how)
    return json.loads(path.read_text(encoding="utf-8"))["best_epoch"]


def parse_args():
    p = argparse.ArgumentParser(description="cross-encoder 재순위화 학습 1회")
    p.add_argument("--layout", choices=LAYOUTS, required=True)
    p.add_argument("--data", choices=("trainpart", "full"), required=True)
    p.add_argument("--epochs", type=int, help="기본: trainpart 2, full = trainpart 최고 epoch")
    p.add_argument("--score-batch", type=int, default=256, help="채점 배치 크기 (결과는 같고 속도·메모리만 다름)")
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(SEED)
    start = time.time()
    device = device_name()
    epochs = args.epochs
    if epochs is None and args.data == "full":
        epochs = full_epochs(args.layout, args.debug)
    cfg = make_config(args.layout, args.debug, epochs)
    if cfg.epochs < 1:
        raise SystemExit(f"epochs는 1 이상: {cfg.epochs}")
    name = f"rerank_{args.layout}"
    print(f"[{name}] data={args.data}, epochs={cfg.epochs}, device={device}")

    # 후보 파일부터 읽는다: 없으면 모델을 받기 전에 바로 멈춘다
    catalog, trainpart, dev, _ = load_splits(args.debug)
    id_list = [item["item_id"] for item in catalog]
    if args.data == "trainpart":
        train_q = trainpart
        cand_rows = load_candidates("trainpart", trainpart, args.debug, cfg.neg_depth)[0]
        dev_rows, dev_scores = load_candidates("dev", dev, args.debug, max(KS))
    else:
        train_q = trainpart + dev
        cand_rows = np.vstack([load_candidates("trainpart", trainpart, args.debug, cfg.neg_depth)[0],
                               load_candidates("dev", dev, args.debug, cfg.neg_depth)[0]])
    gold = gold_rows(train_q, id_list)

    tokenizer, model = load_reranker(MODEL_NAME, device)
    if device == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    special, pad = special_ids(tokenizer), tokenizer.pad_token_id
    items = item_tokens(tokenizer, catalog, cfg.max_len)
    out_dir = model_dir(args.layout, args.data, args.debug)
    history, best, scoring = [], {"recall@10": -1.0}, {"seconds": 0.0}
    if args.data == "trainpart":
        dev_reviews, dev_gold = tokenize_reviews(tokenizer, dev), gold_rows(dev, id_list)

    def on_epoch_end(epoch: int, mean_loss: float) -> None:
        minutes = round((time.time() - start) / 60, 1)
        if args.data != "trainpart":
            print(f"[{name}] epoch {epoch}: 평균 손실 {mean_loss:.4f} ({minutes}분)")
            return
        t = time.time()
        scores, _ = score_candidates(model, dev_reviews, items, dev_rows[:, :EPOCH_K], cfg.layout, special,
                                     cfg.max_len, cfg.review_share, args.score_batch, device, pad)
        r10 = recall_at_k_rows(fuse_rerank(dev_rows[:, :EPOCH_K], dev_scores[:, :EPOCH_K], scores, 1.0), dev_gold, 10)
        scoring["seconds"] += time.time() - t
        history.append({"epoch": epoch, "loss": mean_loss, "recall@10": r10, "minutes": minutes})
        print(f"[{name}] epoch {epoch}: 평균 손실 {mean_loss:.4f}, dev 상위 {EPOCH_K} 재순위화 R@10 {r10:.4f} ({minutes}분)")
        if r10 > best["recall@10"]:                 # 같으면 앞 epoch을 남긴다
            best.update({"epoch": epoch, "recall@10": r10})
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    # 학습을 실제로 시작하면 예전 기록은 무효 (첫 epoch 끝에 모델을 덮어쓴다) → 완료 표시·점수 파일을 먼저 지운다.
    # 중간에 죽어도 '끝난 단계'로 착각하지 않게 (rerank_dev.sh는 기록 JSON이 있으면 건너뛴다).
    # 이 모델에 기대는 하위 완료 표시(test 예측, trainpart면 full 학습·예측까지)도 함께 무효로 지운다
    for marker in stale_markers(args.layout, args.data, args.debug):
        marker.unlink(missing_ok=True)
    if args.data == "trainpart":
        score_path(args.layout, "trainpart", "dev", args.debug).unlink(missing_ok=True)
    train_start = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    result = train(model, tokenize_reviews(tokenizer, train_q), gold, cand_rows, items, special, cfg,
                   device, pad, on_epoch_end)
    # 학습 중 GPU 최대 메모리 (L4 24GB에 들어가는지). 실제로 들어가야 하는 값은 '예약' 쪽. epoch 끝 dev 채점 구간도 포함
    train_gpu_gb = round(torch.cuda.max_memory_allocated() / 1e9, 1) if device == "cuda" else None
    train_gpu_reserved_gb = round(torch.cuda.max_memory_reserved() / 1e9, 1) if device == "cuda" else None
    n_dev = len(dev) if args.data == "trainpart" else 0   # full은 dev도 학습에 씀
    out = {"run": name, "layout": args.layout, "data": args.data, "n_train": len(train_q), "n_dev": n_dev,
           "config": asdict(cfg), "epoch_losses": result["epoch_losses"],
           "train_minutes": round((time.time() - train_start - scoring["seconds"]) / 60, 1),   # 순수 학습 (dev 채점 제외)
           "train_max_gpu_gb": train_gpu_gb, "train_max_gpu_reserved_gb": train_gpu_reserved_gb,
           "candidates": candidate_stats(cand_rows, gold, cfg.neg_depth)}

    if args.data == "trainpart":
        # 최고 epoch 모델로 dev 후보 상위 300 채점 (마지막 epoch이 최고가 아닐 수 있으므로 저장한 모델을 다시 읽는다)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        _, model = load_reranker(str(out_dir), device)
        t = time.time()
        scores, review_scores = score_candidates(model, dev_reviews, items, dev_rows, cfg.layout, special,
                                                 cfg.max_len, cfg.review_share, args.score_batch, device, pad)
        seconds = time.time() - t
        save_scores(score_path(args.layout, "trainpart", "dev", args.debug), dev_rows, scores,
                    [q["query_id"] for q in dev], review_scores)
        per_pair = 1 if review_scores is None else review_scores.shape[2]
        rescored = recall_at_k_rows(fuse_rerank(dev_rows[:, :EPOCH_K], dev_scores[:, :EPOCH_K], scores[:, :EPOCH_K], 1.0),
                                    dev_gold, 10)
        out.update({"history": history, "best_epoch": best["epoch"], "best_recall@10": best["recall@10"],
                    "rescored_recall@10": rescored,   # 점수 파일로 다시 잰 상위 100 (rerank_tune 검산 ②의 기준)
                    "inputs_per_pair": per_pair, "dev_score_minutes": round(seconds / 60, 1),
                    "inputs_per_second": round(dev_rows.size * per_pair / seconds, 1)})
        print(f"[{name}] dev 상위 {dev_rows.shape[1]} 점수 파일 저장 ({seconds / 60:.1f}분, 초당 입력 {out['inputs_per_second']:,.0f}개). "
              f"다시 잰 상위 {EPOCH_K} R@10 {rescored:.4f} (학습 중 {best['recall@10']:.4f}, "
              f"차이 {rescored - best['recall@10']:+.4f}: bf16·묶음 구성 차이로 아주 조금 다를 수 있음)")
    else:
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
    out["minutes"] = round((time.time() - start) / 60, 1)
    metrics_path = train_metrics_path(args.layout, args.data, args.debug)
    save_json(metrics_path, out)
    gpu_note = f", 학습 GPU 최대 {train_gpu_gb}GB (예약 {train_gpu_reserved_gb}GB)" if train_gpu_gb is not None else ""
    print(f"[{name}] 기록 저장: {metrics_path} ({out['minutes']}분{gpu_note})")


if __name__ == "__main__":
    main()
