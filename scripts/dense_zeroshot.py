"""⓪ zero-shot: 학습 없이 상품 길이 256/384/512로 dev 채점 + 길이마다 test 제출 파일 (보고서 행 = dev 최고 길이).

실행: python -m scripts.dense_zeroshot [--debug]
결과: outputs/metrics/dense_zeroshot.json, outputs/submissions/dense_zeroshot_<길이>.csv (3개)
"""
import argparse
import time

from scripts.dense_summary import ITEM_LENS
from scripts.dense_train import device_name, dev_recall, load_splits, save_json, write_test_submission
from src.dense import MODEL_NAME, encode, item_ids, load_model, query_ids
from src.utils import OUTPUT_DIR, SEED, set_seed


def main() -> None:
    p = argparse.ArgumentParser(description="zero-shot Dense 검색")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    set_seed(SEED)
    start = time.time()
    device = device_name()
    name = "dense_zeroshot" + ("_debug" if args.debug else "")

    tokenizer, model = load_model(MODEL_NAME, device)
    catalog, _, dev, test = load_splits(args.debug)
    id_list = [it["item_id"] for it in catalog]
    test_embs = encode(model, query_ids(tokenizer, test), device=device)   # 질의 벡터는 상품 길이와 무관 → 한 번만
    results, submissions = {}, {}
    for length in ITEM_LENS:
        item_embs = encode(model, item_ids(tokenizer, catalog, length), device=device)
        results[length] = dev_recall(model, tokenizer, dev, item_embs, id_list, device)
        print(f"[zero-shot] 상품 {length}토큰: dev R@10 {results[length]['recall@10']:.4f}, "
              f"R@100 {results[length]['recall@100']:.4f}")
        submissions[length] = write_test_submission(model, tokenizer, test, item_embs, id_list,
                                                    f"{name}_{length}", device, q_embs=test_embs)

    # 학습이 없고 세 길이를 이미 다 인코딩해 두었으므로 짧은 길이로 아낄 것이 없다 → dev 최고 길이 (동점이면 짧은 쪽)
    best = max(ITEM_LENS, key=lambda length: results[length]["recall@10"])
    print(f"[zero-shot] dev 최고 길이: {best} → 보고서 'dense retrieval' 행 = {submissions[best].name}")
    save_json(OUTPUT_DIR / "metrics" / f"{name}.json",
              {"results": {str(k): v for k, v in results.items()}, "best_item_len": best, "n_dev": len(dev),
               "submissions": {str(k): str(v) for k, v in submissions.items()},
               "minutes": round((time.time() - start) / 60, 1)})


if __name__ == "__main__":
    main()
