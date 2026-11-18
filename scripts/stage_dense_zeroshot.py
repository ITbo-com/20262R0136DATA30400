"""[2a] Dense retrieval zero-shot: 사전학습 bi-encoder를 학습 없이 그대로 써서 dev/test 검색.

보고서의 'dense retrieval' 비교 행이자 LTR feature로 쓴다. 이 모델은 dot product로 학습됐으므로 정규화하지 않는다.
저장: dense_zs_{dev,test,test_seen}.npz (결과가 없는 split만 계산) / 제출: dense_zeroshot.csv
실행: python -m scripts.stage_dense_zeroshot [--debug] [--force]   (GPU 권장)
"""
from src.dense import Encoder, encode, get_device, search
from src.pipeline import LTR_SPLITS, start_stage
from src.runs import Run
from src.text import item_text, query_text


def main() -> None:
    stage, _ = start_stage(__doc__)
    todo = stage.todo("dense_zs", LTR_SPLITS)
    if not todo:
        return
    cfg, data = stage.cfg["dense"], stage.data
    encoder = Encoder(cfg["model"]).to(get_device())
    items = encode(encoder, [item_text(it) for it in data.catalog], cfg["item_max_tokens"], cfg["batch_size"])
    for s in todo:
        texts = [query_text(q["reviews"], cfg["words_per_review"]) for q in data.queries[s]]
        q_emb = encode(encoder, texts, cfg["query_max_tokens"], cfg["batch_size"])
        idx, sc = search(q_emb, items, data.pools[s], cfg["topk"])
        run = Run(data.query_ids(s), idx, sc)
        stage.save("dense_zs", s, run)
        if s == "dev":
            stage.evaluate("dense_zs", run, ks=(10, 50, 100, 200))
        elif s == "test":
            stage.submit("dense_zeroshot", run)


if __name__ == "__main__":
    main()
