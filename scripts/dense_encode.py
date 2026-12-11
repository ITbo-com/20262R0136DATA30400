"""Dense 벡터 저장 (GPU, 스펙 4절): 학습한 bi-encoder로 상품·질의 벡터를 만들어 파일로 남긴다.

  trainpart 모델 → 상품 + dev 질의 2,000개 + trainpart 질의 18,000개 (dev 튜닝용 / 재순위화 학습 오답 후보용)
  full 모델      → 상품 + test 질의 19,858개  (Kaggle용)
두 모델은 가중치가 달라 벡터 공간이 다르다 → 같은 모델이 만든 상품·질의 벡터끼리만 짝지어 쓴다 (scripts.make_runs).

실행: python -m scripts.dense_encode [--run dense_listwise_384] [--only trainpart|full] [--skip-existing] [--debug]
  --run           : Dense 결과 이름 (기본 scripts/hybrid_files.py의 DENSE_RUN). 손실·상품 길이·증강 여부를 이름에서 읽는다
  --only          : 한 모델만 (full = 최종 재현용)
  --skip-existing : 이미 있는 벡터 파일은 다시 만들지 않는다 (재순위화 준비: trainpart 질의 벡터만 새로 만들 때).
                    Dense 모델을 다시 학습했다면 쓰지 말 것 (예전 벡터가 그대로 남는다)
  --debug         : 작은 부분집합 + 학습 전 기본 모델 → 학습된 모델이 없는 로컬에서도 흐름 확인
결과: outputs/embeddings/<run>_trainpart_{items,dev,trainpart}.npz, <run>_full_{items,test}.npz
"""
import argparse
import re
import time

import numpy as np
import torch

from scripts.dense_summary import train_args
from scripts.dense_train import device_name, load_splits
from scripts.hybrid_files import DENSE_RUN, embedding_path, tag
from src.dense import MODEL_NAME, encode, item_ids, load_model, query_ids
from src.retrieval import save_embeddings
from src.utils import OUTPUT_DIR, SEED, require, set_seed

RUN_RE = re.compile(r"dense_(listwise|pointwise)_(\d+)(_aug)?")
WHATS = {"trainpart": ("items", "dev", "trainpart"), "full": ("items", "test")}   # 모델 → 만들 벡터 파일


def parse_run(run: str) -> tuple[str, int, bool]:
    """Dense 결과 이름 → (손실, 상품 토큰 길이, 증강 여부). 예: dense_listwise_384_aug → ("listwise", 384, True)"""
    m = RUN_RE.fullmatch(run)
    if m is None:
        raise ValueError(f"Dense 결과 이름이 아님: {run!r} (예: dense_listwise_384, dense_listwise_384_aug)")
    return m.group(1), int(m.group(2)), m.group(3) is not None


def files_to_make(run: str, model_data: str, skip_existing: bool) -> list[str]:
    """이 모델로 만들 벡터 파일 (items, dev, trainpart, test 중). skip_existing이면 이미 있는 파일은 뺀다."""
    whats = list(WHATS[model_data])
    if skip_existing:
        whats = [what for what in whats if not embedding_path(run, model_data, what).exists()]
    return whats


def encode_what(tokenizer, model, what: str, catalog: list[dict], queries_of: dict[str, list[dict]],
                item_len: int, device) -> tuple[np.ndarray, list[str]]:
    """벡터 파일 하나 → (벡터, 줄 순서 ID). items = 상품 (학습 때와 같은 길이에서 자름), 나머지 = 그 split의 질의."""
    if what == "items":
        return encode(model, item_ids(tokenizer, catalog, item_len), device=device), [it["item_id"] for it in catalog]
    queries = queries_of[what]
    return encode(model, query_ids(tokenizer, queries), device=device), [q["query_id"] for q in queries]


def main() -> None:
    p = argparse.ArgumentParser(description="Dense 벡터 저장")
    p.add_argument("--run", default=DENSE_RUN)
    p.add_argument("--only", choices=tuple(WHATS))
    p.add_argument("--skip-existing", action="store_true", help="이미 있는 벡터 파일은 건너뜀")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    loss, item_len, augment = parse_run(args.run)
    run = tag(args.run, args.debug)
    device = device_name()
    catalog, trainpart, dev, test = load_splits(args.debug)
    queries_of = {"dev": dev, "test": test, "trainpart": trainpart}
    model_datas = [args.only] if args.only else list(WHATS)
    todo = {model_data: files_to_make(run, model_data, args.skip_existing) for model_data in model_datas}

    # 모델 폴더가 하나라도 없으면 GPU를 쓰기 전에 바로 멈춘다 (make_runs와 같은 이유)
    sources = {}
    for model_data in model_datas:
        if not todo[model_data]:
            continue
        if args.debug:
            sources[model_data] = MODEL_NAME   # 학습 전 기본 모델 (흐름 확인용)
        else:
            hint = ("python -m scripts.dense_train " + " ".join(train_args(loss, item_len, model_data, augment=augment))
                    + "  (dense_all.sh는 metrics JSON이 이미 있으면 다시 학습하지 않으므로 지운 모델은 직접 다시 학습)\n"
                    + f"다시 학습했다면 예전 벡터와 섞이지 않게 outputs/embeddings/{run}_{model_data}_*.npz를 먼저 지울 것 "
                    + "(--skip-existing은 있는 파일을 그대로 둔다)")
            sources[model_data] = str(require(OUTPUT_DIR / "models" / f"{run}_{model_data}", hint))

    for model_data in model_datas:
        if not todo[model_data]:
            print(f"[{run}] {model_data} 모델: 벡터 파일이 모두 있어 건너뜀 (--skip-existing)")
            continue
        start = time.time()
        tokenizer, model = load_model(sources[model_data], device)
        for what in todo[model_data]:
            embs, ids = encode_what(tokenizer, model, what, catalog, queries_of, item_len, device)
            save_embeddings(embedding_path(run, model_data, what), embs, ids)
        print(f"[{run}] {model_data} 모델: {', '.join(todo[model_data])} 벡터 저장 "
              f"({(time.time() - start) / 60:.1f}분, {device})")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
