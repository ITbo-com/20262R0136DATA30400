"""Dense bi-encoder 학습 1회.

  --data trainpart : train 18,000건으로 학습, epoch마다 dev 2,000건 채점, dev 최고 epoch 모델 저장 + 그 모델로 test 예측
                     (outputs/submissions/<이름>_trainpart.csv)
  --data full      : train 20,000건 전부로 학습 → test 예측 → Kaggle 제출 파일
  --debug          : 작은 부분집합으로 흐름만 확인 (로컬 CPU 가능, 결과 이름에 _debug)

실행 예:
  python -m scripts.dense_train --loss listwise --item-len 512 --data trainpart
  python -m scripts.dense_train --loss listwise --item-len 512 --data full --epochs 2
"""
import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from scripts.bm25 import EVAL_KS
from scripts.dense_summary import ITEM_LENS
from src.data import load_catalog, load_test, load_train
from src.dense import MODEL_NAME, encode, item_ids, load_model, query_ids, ranked_item_ids, special_ids, tokenize_reviews
from src.evaluate import recall_at_k
from src.splits import load_dev_query_ids
from src.submission import validate_submission, write_submission
from src.train_dense import LOSSES, TrainConfig, train
from src.utils import OUTPUT_DIR, SEED, TOP_K, set_seed

# --debug 부분집합 크기 (흐름 확인용)
DEBUG = {"n_train": 64, "n_dev": 32, "n_test": 32, "n_items": 512, "batch_size": 8, "epochs": 1}


def run_name(loss: str, item_len: int, augment: bool, debug: bool) -> str:
    """결과 파일 이름. 예: dense_listwise_512, dense_pointwise_256_aug_debug"""
    return f"dense_{loss}_{item_len}" + ("_aug" if augment else "") + ("_debug" if debug else "")


def device_name() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_splits(debug: bool):
    """(catalog, trainpart, dev, test). debug면 작은 부분집합 (train·dev 정답 상품은 catalog에 반드시 포함)."""
    catalog, train_all, test = load_catalog(), load_train(), load_test()
    dev_ids = set(load_dev_query_ids())
    trainpart = [q for q in train_all if q["query_id"] not in dev_ids]
    dev = [q for q in train_all if q["query_id"] in dev_ids]
    if debug:
        trainpart, dev, test = trainpart[:DEBUG["n_train"]], dev[:DEBUG["n_dev"]], test[:DEBUG["n_test"]]
        keep = {q["item_id"] for q in trainpart + dev}
        catalog = [it for i, it in enumerate(catalog) if i < DEBUG["n_items"] or it["item_id"] in keep]
    return catalog, trainpart, dev, test


def dev_recall(model, tokenizer, dev: list[dict], item_embs, id_list: list[str], device) -> dict[str, float]:
    """dev 질의를 인코딩해 Recall@10, @100 계산 (상품 벡터는 미리 만든 것을 받음)."""
    q_embs = encode(model, query_ids(tokenizer, dev), device=device)
    ranked = ranked_item_ids(q_embs, item_embs, id_list, k=max(EVAL_KS))
    preds = {q["query_id"]: items for q, items in zip(dev, ranked)}
    gold = {q["query_id"]: q["item_id"] for q in dev}
    return {f"recall@{k}": recall_at_k(preds, gold, k=k) for k in EVAL_KS}


def write_test_submission(q_embs, item_embs, test: list[dict], id_list: list[str], name: str) -> Path:
    """test 질의 벡터 → 상위 10개 → outputs/submissions/<name>.csv → 형식 검사."""
    ranked = ranked_item_ids(q_embs, item_embs, id_list, k=TOP_K)
    test_ids = [q["query_id"] for q in test]
    path = OUTPUT_DIR / "submissions" / f"{name}.csv"
    write_submission(dict(zip(test_ids, ranked)), test_ids, path)
    validate_submission(path, test_ids, set(id_list))
    print(f"제출 파일 저장 및 형식 검사 통과: {path} ({len(test_ids):,}행)")
    return path


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 기록 JSON은 러너가 "끝난 단계"로 보는 표시라, 쓰다 끊겨도 최종 경로에 깨진 파일이 남으면 안 된다:
    # 임시 파일에 다 쓴 뒤 os.replace로 한 번에 바꾼다 (실패하면 임시 파일을 지우고 예외를 그대로 올림)
    tmp = path.with_name(path.name + ".partial")
    try:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def parse_args():
    p = argparse.ArgumentParser(description="Dense bi-encoder 학습 1회")
    p.add_argument("--loss", choices=LOSSES, required=True)
    p.add_argument("--item-len", type=int, choices=ITEM_LENS, required=True)
    p.add_argument("--data", choices=("trainpart", "full"), required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(SEED)
    start = time.time()
    device = device_name()
    name = run_name(args.loss, args.item_len, args.augment, args.debug)
    print(f"[{name}] data={args.data}, device={device}")

    tokenizer, model = load_model(MODEL_NAME, device)
    # 중간 결과를 버렸다가 역전파 때 다시 계산해 메모리를 아낀다. CPU(--debug)에서도 켠다: 끄면 배치 8에서도 5GB 넘게 써서 노트북에서 죽었다
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    catalog, trainpart, dev, test = load_splits(args.debug)
    train_q = trainpart if args.data == "trainpart" else trainpart + dev
    id_list = [it["item_id"] for it in catalog]           # 행 번호 순서 = catalog 순서
    row_of = {iid: i for i, iid in enumerate(id_list)}
    cat_tokens = item_ids(tokenizer, catalog, args.item_len)
    pos_tokens = [cat_tokens[row_of[q["item_id"]]] for q in train_q]
    test_tok = query_ids(tokenizer, test)                 # test 질의 토큰은 한 번만 만든다 (예측할 때마다 재사용)

    cfg = TrainConfig(loss=args.loss, epochs=args.epochs, augment=args.augment)
    if args.debug:
        cfg.batch_size, cfg.epochs = DEBUG["batch_size"], DEBUG["epochs"]
    model_dir = OUTPUT_DIR / "models" / f"{name}_{args.data}"
    history, best = [], {"recall@10": -1.0}

    def on_epoch_end(epoch: int, mean_loss: float) -> None:
        minutes = round((time.time() - start) / 60, 1)
        if args.data != "trainpart":
            print(f"[{name}] epoch {epoch}: 평균 손실 {mean_loss:.4f} ({minutes}분)")
            return
        item_embs = encode(model, cat_tokens, device=device)
        metrics = dev_recall(model, tokenizer, dev, item_embs, id_list, device)
        history.append({"epoch": epoch, "loss": mean_loss, **metrics, "minutes": minutes})
        print(f"[{name}] epoch {epoch}: 평균 손실 {mean_loss:.4f}, dev R@10 {metrics['recall@10']:.4f}, "
              f"R@100 {metrics['recall@100']:.4f} ({minutes}분)")
        if metrics["recall@10"] > best["recall@10"]:
            best.update(epoch=epoch, **metrics)
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            # 같은 모델·상품 벡터로 test도 예측해 둔다 (Kaggle에서 6개 설정을 모두 비교하려고, 약 1분)
            best["submission"] = str(write_test_submission(encode(model, test_tok, device=device), item_embs,
                                                           test, id_list, f"{name}_trainpart"))

    result = train(model, tokenize_reviews(tokenizer, train_q), pos_tokens, special_ids(tokenizer), cfg,
                   device, tokenizer.pad_token_id, on_epoch_end)

    out = {"run": name, "data": args.data, "item_len": args.item_len, "n_train": len(train_q),
           "config": asdict(cfg), "epoch_losses": result["epoch_losses"], "bias": result["bias"]}
    if args.data == "trainpart":
        out.update(history=history, best_epoch=best["epoch"], submission=best["submission"],
                   **{f"best_{k}": best[k] for k in ("recall@10", "recall@100")})
        metrics_path = OUTPUT_DIR / "metrics" / f"{name}.json"
    else:
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        item_embs = encode(model, cat_tokens, device=device)
        out["submission"] = str(write_test_submission(encode(model, test_tok, device=device), item_embs,
                                                      test, id_list, name))
        metrics_path = OUTPUT_DIR / "metrics" / f"{name}_full.json"
    out["minutes"] = round((time.time() - start) / 60, 1)
    save_json(metrics_path, out)
    print(f"[{name}] 기록 저장: {metrics_path} ({out['minutes']}분)")


if __name__ == "__main__":
    main()
