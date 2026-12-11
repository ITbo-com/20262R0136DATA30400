"""Dense 벡터 저장 (GPU, 스펙 4절): 학습한 bi-encoder로 상품·질의 벡터를 만들어 파일로 남긴다.

  trainpart 모델 → 상품 + dev 질의 2,000개    (dev 튜닝용: dev 질의를 학습에 쓰지 않은 모델)
  full 모델      → 상품 + test 질의 19,858개  (Kaggle용)
두 모델은 가중치가 달라 벡터 공간이 다르다 → 같은 모델이 만든 상품·질의 벡터끼리만 짝지어 쓴다 (scripts.make_runs).

실행: python -m scripts.dense_encode [--run dense_listwise_384] [--only trainpart|full] [--debug]
  --run   : Dense 결과 이름 (기본 scripts/hybrid_files.py의 DENSE_RUN). 손실·상품 길이·증강 여부를 이름에서 읽는다
  --only  : 한 모델만 (full = 최종 재현용)
  --debug : 작은 부분집합 + 학습 전 기본 모델 → 학습된 모델이 없는 로컬에서도 흐름 확인
결과: outputs/embeddings/<run>_trainpart_items.npz, <run>_trainpart_dev.npz, <run>_full_items.npz, <run>_full_test.npz
"""
import argparse
import re
import time

import torch

from scripts.dense_summary import train_args
from scripts.dense_train import device_name, load_splits
from scripts.hybrid_files import DENSE_RUN, embedding_path, tag
from src.dense import MODEL_NAME, encode, item_ids, load_model, query_ids
from src.retrieval import save_embeddings
from src.utils import OUTPUT_DIR, SEED, require, set_seed

RUN_RE = re.compile(r"dense_(listwise|pointwise)_(\d+)(_aug)?")
QUERY_SPLIT = {"trainpart": "dev", "full": "test"}   # 모델 → 함께 인코딩할 질의


def parse_run(run: str) -> tuple[str, int, bool]:
    """Dense 결과 이름 → (손실, 상품 토큰 길이, 증강 여부). 예: dense_listwise_384_aug → ("listwise", 384, True)"""
    m = RUN_RE.fullmatch(run)
    if m is None:
        raise ValueError(f"Dense 결과 이름이 아님: {run!r} (예: dense_listwise_384, dense_listwise_384_aug)")
    return m.group(1), int(m.group(2)), m.group(3) is not None


def encode_pair(tokenizer, model, catalog: list[dict], queries: list[dict], item_len: int, device):
    """같은 모델로 (상품 벡터 [상품 수 × H], 질의 벡터 [질의 수 × H]). 상품 길이는 학습 때와 같게."""
    item_embs = encode(model, item_ids(tokenizer, catalog, item_len), device=device)
    query_embs = encode(model, query_ids(tokenizer, queries), device=device)
    return item_embs, query_embs


def main() -> None:
    p = argparse.ArgumentParser(description="Dense 벡터 저장")
    p.add_argument("--run", default=DENSE_RUN)
    p.add_argument("--only", choices=tuple(QUERY_SPLIT))
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    loss, item_len, augment = parse_run(args.run)
    run = tag(args.run, args.debug)
    device = device_name()
    catalog, _, dev, test = load_splits(args.debug)
    queries_of = {"dev": dev, "test": test}
    item_id_list = [item["item_id"] for item in catalog]
    model_datas = [args.only] if args.only else list(QUERY_SPLIT)

    # 모델 폴더가 하나라도 없으면 GPU를 쓰기 전에 바로 멈춘다 (make_runs와 같은 이유)
    sources = {}
    for model_data in model_datas:
        if args.debug:
            sources[model_data] = MODEL_NAME   # 학습 전 기본 모델 (흐름 확인용)
        else:
            hint = ("python -m scripts.dense_train " + " ".join(train_args(loss, item_len, model_data, augment=augment))
                    + "  (dense_all.sh는 metrics JSON이 이미 있으면 다시 학습하지 않으므로 지운 모델은 직접 다시 학습)")
            sources[model_data] = str(require(OUTPUT_DIR / "models" / f"{run}_{model_data}", hint))

    for model_data in model_datas:
        start = time.time()
        tokenizer, model = load_model(sources[model_data], device)
        split = QUERY_SPLIT[model_data]
        queries = queries_of[split]
        item_embs, query_embs = encode_pair(tokenizer, model, catalog, queries, item_len, device)
        save_embeddings(embedding_path(run, model_data, "items"), item_embs, item_id_list)
        save_embeddings(embedding_path(run, model_data, split), query_embs, [q["query_id"] for q in queries])
        print(f"[{run}] {model_data} 모델: 상품 {len(catalog):,}개 + {split} 질의 {len(queries):,}개 벡터 저장 "
              f"({(time.time() - start) / 60:.1f}분, {device})")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
