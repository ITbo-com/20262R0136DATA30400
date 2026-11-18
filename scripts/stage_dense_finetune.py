"""[2b] Bi-encoder fine-tuning (LTR 1) → trainpart/dev/test 검색.

학습: trainpart 1.8만 건. InfoNCE(in-batch + BM25 hard negative), 리뷰 3~5개 무작위 선택 증강.
fine-tuning은 cosine 유사도로 학습하므로 검색도 정규화된 벡터로 한다.
trainpart 검색 결과는 cross-encoder 학습용 negative 후보가 된다.
저장: models/biencoder/final, dense_ft_{split}.npz (결과가 없는 split만 계산) / 제출: dense_ft.csv
실행: python -m scripts.stage_dense_finetune [--debug] [--force]   (GPU 필요)
"""
from src.biencoder_train import train_biencoder
from src.dense import Encoder, encode, get_device, search
from src.pipeline import start_stage
from src.runs import Run
from src.text import item_text, query_text


def main() -> None:
    stage, _ = start_stage(__doc__)
    todo = stage.todo("dense_ft")
    if not todo:
        return
    cfg, data = stage.cfg, stage.data
    d = cfg["dense"]
    model_dir = stage.model_dir("biencoder")
    final = model_dir / "final"
    item_texts = [item_text(it) for it in data.catalog]
    if final.exists():
        encoder = Encoder(str(final)).to(get_device())
        print(f"[dense_ft] 학습된 모델 사용: {final}")
    else:
        encoder = Encoder(d["model"]).to(get_device())
        train_biencoder(encoder, item_texts, data.queries["trainpart"], data.gold_idx["trainpart"],
                        stage.load("bm25", "trainpart").item_idx, cfg, model_dir)
        encoder.save(final)

    items = encode(encoder, item_texts, d["item_max_tokens"], d["batch_size"], normalize=True)
    for s in todo:
        texts = [query_text(q["reviews"], d["words_per_review"]) for q in data.queries[s]]
        idx, sc = search(encode(encoder, texts, d["query_max_tokens"], d["batch_size"], normalize=True),
                         items, data.pools[s], d["topk"])
        run = Run(data.query_ids(s), idx, sc)
        stage.save("dense_ft", s, run)
        if s == "dev":
            stage.evaluate("dense_ft", run, ks=(10, 50, 100, 200))
        elif s == "test":
            stage.submit("dense_ft", run)


if __name__ == "__main__":
    main()
