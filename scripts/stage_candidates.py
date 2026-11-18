"""[3] 후보 합치기: 여러 검색 결과를 RRF로 합쳐 질의마다 상위 50개 후보를 만든다.

--runs로 합칠 결과를 바꿀 수 있다 (예: GPU 없이 BM25만: --runs bm25).
저장: candidates_{split}.npz (결과가 없는 split만 계산) / 제출: rrf.csv
실행: python -m scripts.stage_candidates [--runs bm25 dense_zs dense_ft] [--debug] [--force]
"""
from src.candidates import rrf_fuse
from src.pipeline import start_stage


def main() -> None:
    stage, args = start_stage(__doc__, lambda p: p.add_argument(
        "--runs", nargs="+", help="합칠 결과 이름 (기본: config candidates.runs)"))
    todo = stage.todo("candidates")
    if not todo:
        return
    cfg = stage.cfg["candidates"]
    names = args.runs or cfg["runs"]
    for s in todo:
        # dense zero-shot은 trainpart를 검색하지 않으므로 trainpart에서는 뺀다
        use = [n for n in names if not (s == "trainpart" and n == "dense_zs")]
        fused = rrf_fuse([stage.load(n, s) for n in use], cfg["rrf_k"], cfg["topk"], cfg["keep_top"])
        stage.save("candidates", s, fused)
        if s == "dev":
            stage.evaluate("candidates", fused, ks=(10, cfg["topk"]))
        elif s == "test":
            stage.submit("rrf", fused)


if __name__ == "__main__":
    main()
