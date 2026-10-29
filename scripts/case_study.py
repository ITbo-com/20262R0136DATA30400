"""보고서 '사례 연구'용: dev에서 성공(정답 1위)과 실패(정답이 top-10 밖) 사례를 단계별 정답 순위와 함께 뽑는다.

실행: python -m scripts.case_study [--n 3] [--debug]
출력: 화면 + OUTPUT_DIR/case_study.md
"""
import random

from src.data import clean_text
from src.pipeline import start_stage
from src.utils import SEED, TOP_K

STAGES = ("bm25", "dense_zs", "dense_ft", "candidates", "rerank", "final")


def gold_rank(item_row, gold: int) -> int | None:
    hits = [r for r, j in enumerate(item_row.tolist(), start=1) if j == gold]
    return hits[0] if hits else None


def main() -> None:
    stage, args = start_stage(__doc__, lambda p: p.add_argument("--n", type=int, default=3, help="종류별 사례 수"))
    data = stage.data
    runs = {n: stage.load(n, "dev") for n in STAGES if stage.run_path(n, "dev").exists()}
    final = stage.load("final", "dev")
    gold = data.gold_idx["dev"]
    ranks = [gold_rank(final.item_idx[i], g) for i, g in enumerate(gold)]
    success = [i for i, r in enumerate(ranks) if r == 1]
    failure = [i for i, r in enumerate(ranks) if r is None or r > TOP_K]
    rng = random.Random(SEED)
    picks = [("성공", i) for i in rng.sample(success, min(args.n, len(success)))]
    picks += [("실패", i) for i in rng.sample(failure, min(args.n, len(failure)))]

    lines = []
    for label, i in picks:
        q = data.queries["dev"][i]
        lines.append(f"## [{label}] {q['query_id']} — 정답 {q['item_id']}: {data.catalog[gold[i]]['title']}")
        lines.append("단계별 정답 순위: " + ", ".join(
            f"{n}={gold_rank(r.item_idx[i], gold[i]) or '밖'}" for n, r in runs.items()))
        lines.append("리뷰:")
        lines += [f"- ({r['rating']:.0f}★) {clean_text(r['text'])[:300]}" for r in q["reviews"]]
        lines.append("최종 top-3:")
        lines += [f"  {rank}. {data.item_ids[j]} {data.catalog[j]['title']}"
                  for rank, j in enumerate(final.item_idx[i][:3].tolist(), start=1)]
        lines.append("")
    text = "\n".join(lines)
    print(text)
    out = stage.root / "case_study.md"
    out.write_text(text, encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
