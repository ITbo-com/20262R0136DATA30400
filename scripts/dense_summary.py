"""Dense 실험 결과 정리: ⓪ zero-shot + ① 6개 묶음 표(보고서용) → 손실별 최고 길이 → 다음에 칠 명령어.

실행: python -m scripts.dense_summary
결과: 콘솔 표 + outputs/metrics/dense_grid.csv
"""
import csv
import json

from src.train_dense import LOSSES
from src.utils import OUTPUT_DIR

ITEM_LENS = (256, 384, 512)
MIN_GAIN = 0.005   # 이보다 작은 차이는 시드에 따른 흔들림일 수 있다


def clears_min_gain(diff: float) -> bool:
    """diff ≥ MIN_GAIN인지. R@10은 1/2000 단위라 정확히 0.005 차이가 나올 수 있다 → 부동소수 오차를 반올림으로 없앤다."""
    return round(diff, 6) >= MIN_GAIN


def best_epoch(history: list[dict]) -> dict:
    """dev R@10이 가장 높은 epoch 기록 (동점이면 앞 epoch)."""
    return max(history, key=lambda h: (h["recall@10"], -h["epoch"]))


def pick_length(recalls: dict[int, float]) -> int:
    """dev R@10이 최고값과 MIN_GAIN 미만 차이인 길이 중 가장 짧은 것 (짧을수록 학습·인코딩이 싸다)."""
    top = max(recalls.values())
    return min(length for length, r in recalls.items() if not clears_min_gain(top - r))


def load_run(name: str) -> dict | None:
    path = OUTPUT_DIR / "metrics" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    zeroshot = load_run("dense_zeroshot")
    if zeroshot:
        for length, r in zeroshot["results"].items():
            print(f"[zero-shot] 상품 {length}토큰: R@10 {r['recall@10']:.4f}, R@100 {r['recall@100']:.4f}")
        print(f"[zero-shot] 제출 길이: {zeroshot['best_item_len']}")

    rows = []
    for loss in LOSSES:
        for length in ITEM_LENS:
            run = load_run(f"dense_{loss}_{length}")
            if run is None:
                print(f"아직 없음: dense_{loss}_{length}")
                continue
            best = best_epoch(run["history"])
            rows.append({"loss": loss, "item_len": length, "best_epoch": best["epoch"],
                         "recall@10": best["recall@10"], "recall@100": best["recall@100"],
                         "minutes": run["minutes"]})
            print(f"[{loss:9s} {length}] best epoch {best['epoch']}: R@10 {best['recall@10']:.4f}, "
                  f"R@100 {best['recall@100']:.4f} ({run['minutes']}분)")
    if rows:
        path = OUTPUT_DIR / "metrics" / "dense_grid.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"표 저장: {path}")

    finalists = []
    for loss in LOSSES:
        mine = [r for r in rows if r["loss"] == loss]
        if len(mine) < len(ITEM_LENS):
            continue
        length = pick_length({r["item_len"]: r["recall@10"] for r in mine})
        finalists.append(next(r for r in mine if r["item_len"] == length))
    if finalists:
        print("\nKaggle 제출용 full 재학습 (손실별 최고 길이, dev 최고 epoch 수):")
        for r in finalists:
            print(f"  python -m scripts.dense_train --loss {r['loss']} --item-len {r['item_len']} "
                  f"--data full --epochs {r['best_epoch']}")
        top = max(finalists, key=lambda r: r["recall@10"])
        aug = load_run(f"dense_{top['loss']}_{top['item_len']}_aug")
        if aug is None:
            print("\n② 증강 실험 (trainpart):")
            print(f"  python -m scripts.dense_train --loss {top['loss']} --item-len {top['item_len']} "
                  f"--data trainpart --augment")
        else:
            aug_best = best_epoch(aug["history"])
            gain = aug_best["recall@10"] - top["recall@10"]
            print(f"\n② 증강: R@10 {aug_best['recall@10']:.4f} (증강 없음 대비 {gain:+.4f})")
            if clears_min_gain(gain):
                print("  좋아졌으므로 full 재학습:")
                print(f"  python -m scripts.dense_train --loss {top['loss']} --item-len {top['item_len']} "
                      f"--data full --epochs {aug_best['epoch']} --augment")
            else:
                print(f"  {MIN_GAIN} 미만 → 증강은 채택하지 않음")


if __name__ == "__main__":
    main()
