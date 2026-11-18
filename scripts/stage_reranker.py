"""[4] Cross-encoder 재정렬 (LTR 2): trainpart 후보로 listwise 학습 → dev/test 후보 50개 점수.

저장: models/reranker/final, rerank_{dev,test,test_seen}.npz (결과가 없는 split만 계산) / 제출: rerank.csv
실행: python -m scripts.stage_reranker [--debug] [--force]   (GPU 필요)
"""
from src.dense import get_device
from src.pipeline import LTR_SPLITS, start_stage
from src.reranker import CrossEncoder, score_candidates, train_reranker
from src.runs import rerank_run
from src.text import item_text


def main() -> None:
    stage, _ = start_stage(__doc__)
    todo = stage.todo("rerank", LTR_SPLITS)
    if not todo:
        return
    cfg, data = stage.cfg, stage.data
    r = cfg["reranker"]
    model_dir = stage.model_dir("reranker")
    final = model_dir / "final"
    item_texts = [item_text(it) for it in data.catalog]
    if final.exists():
        ce = CrossEncoder(str(final)).to(get_device())
        print(f"[rerank] 학습된 모델 사용: {final}")
    else:
        ce = CrossEncoder(r["model"]).to(get_device())
        train_reranker(ce, item_texts, data.queries["trainpart"], data.gold_idx["trainpart"],
                       stage.load("candidates", "trainpart").item_idx, cfg, model_dir)
        ce.save(final)

    for s in todo:
        cands = stage.load("candidates", s)
        scores = score_candidates(ce, item_texts, data.queries[s], cands.item_idx, r["words_per_review"],
                                  r["max_tokens"], r["score_batch_size"])
        run = rerank_run(cands, scores)
        stage.save("rerank", s, run)
        if s == "dev":
            stage.evaluate("rerank", run)
        elif s == "test":
            stage.submit("rerank", run)


if __name__ == "__main__":
    main()
