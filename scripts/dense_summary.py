"""Dense 실험 결과 정리: ⓪ zero-shot + ① 6개 묶음 표(보고서용) → 손실별 최고 길이 → 다음 단계.

실행: python -m scripts.dense_summary
결과: 콘솔 표 + outputs/metrics/dense_grid.csv
다음 단계(next_run)는 scripts/dense_followup.py가 자동으로 실행한다 (scripts/dense_all.sh).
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


def submission_files() -> list[str]:
    """Kaggle에 낼 Dense 제출 파일 이름들 (outputs/submissions/dense_*.csv, debug 제외)."""
    folder = OUTPUT_DIR / "submissions"
    return sorted(p.name for p in folder.glob("dense_*.csv") if "_debug" not in p.name)


def grid_rows(load=load_run) -> list[dict]:
    """① 6개 묶음 중 끝난 실행의 표 행: 손실, 길이, dev 최고 epoch와 그때 점수, 걸린 시간."""
    rows = []
    for loss in LOSSES:
        for length in ITEM_LENS:
            run = load(f"dense_{loss}_{length}")
            if run is None:
                continue
            best = best_epoch(run["history"])
            rows.append({"loss": loss, "item_len": length, "best_epoch": best["epoch"],
                         "recall@10": best["recall@10"], "recall@100": best["recall@100"],
                         "minutes": run["minutes"]})
    return rows


def finalists(rows: list[dict]) -> list[dict]:
    """손실마다 세 길이가 다 끝났으면 pick_length로 고른 행 하나 → Kaggle 제출용 full 재학습 대상."""
    out = []
    for loss in LOSSES:
        mine = [r for r in rows if r["loss"] == loss]
        if len(mine) < len(ITEM_LENS):
            continue
        length = pick_length({r["item_len"]: r["recall@10"] for r in mine})
        out.append(next(r for r in mine if r["item_len"] == length))
    return out


def top_finalist(final: list[dict]) -> dict:
    """손실별 후보 중 dev R@10 최고 (동점이면 LOSSES 순서상 앞) → 증강 실험 대상."""
    return max(final, key=lambda r: r["recall@10"])


def augment_gain(top: dict, aug: dict) -> tuple[dict, float]:
    """증강 실행의 dev 최고 epoch 기록, 그리고 증강 없는 같은 설정(top) 대비 R@10 향상폭."""
    aug_best = best_epoch(aug["history"])
    return aug_best, aug_best["recall@10"] - top["recall@10"]


def train_args(loss: str, item_len: int, data: str, epochs: int | None = None, augment: bool = False) -> list[str]:
    """scripts.dense_train 명령줄 인자 목록."""
    args = ["--loss", loss, "--item-len", str(item_len), "--data", data]
    if epochs is not None:
        args += ["--epochs", str(epochs)]
    if augment:
        args.append("--augment")
    return args


def next_run(load=load_run) -> tuple[str, list[str]] | None:
    """지금 결과 파일 상태에서 다음에 돌릴 (결과 이름, dense_train 인자). 다 끝났으면 None.

    순서: 손실별 full 재학습 → 증강 trainpart (두 후보 중 dev 최고 설정) → 증강이 MIN_GAIN 이상 좋으면 증강 full 재학습.
    결과 이름 = dense_train이 마지막에 쓰는 outputs/metrics/<이름>.json → 이 파일이 있으면 끝난 단계로 본다.
    """
    final = finalists(grid_rows(load))
    if len(final) < len(LOSSES):
        raise ValueError("① 6개 묶음이 아직 다 끝나지 않음 → scripts/dense_grid.sh부터 실행")
    for r in final:
        name = f"dense_{r['loss']}_{r['item_len']}_full"
        if load(name) is None:
            return name, train_args(r["loss"], r["item_len"], "full", epochs=r["best_epoch"])
    top = top_finalist(final)
    name = f"dense_{top['loss']}_{top['item_len']}_aug"
    aug = load(name)
    if aug is None:
        return name, train_args(top["loss"], top["item_len"], "trainpart", augment=True)
    aug_best, gain = augment_gain(top, aug)
    if clears_min_gain(gain) and load(f"{name}_full") is None:
        return f"{name}_full", train_args(top["loss"], top["item_len"], "full", epochs=aug_best["epoch"], augment=True)
    return None


def main() -> None:
    zeroshot = load_run("dense_zeroshot")
    if zeroshot:
        for length, r in zeroshot["results"].items():
            print(f"[zero-shot] 상품 {length}토큰: R@10 {r['recall@10']:.4f}, R@100 {r['recall@100']:.4f}")
        print(f"[zero-shot] dev 최고 길이: {zeroshot['best_item_len']} (보고서 'dense retrieval' 행)")

    rows = grid_rows()
    by_key = {(r["loss"], r["item_len"]): r for r in rows}
    for loss in LOSSES:
        for length in ITEM_LENS:
            r = by_key.get((loss, length))
            if r is None:
                print(f"아직 없음: dense_{loss}_{length}")
                continue
            print(f"[{loss:9s} {length}] best epoch {r['best_epoch']}: R@10 {r['recall@10']:.4f}, "
                  f"R@100 {r['recall@100']:.4f} ({r['minutes']}분)")
    if rows:
        path = OUTPUT_DIR / "metrics" / "dense_grid.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"표 저장: {path}")

    final = finalists(rows)
    if len(final) == len(LOSSES):
        print("\nKaggle 제출용 full 재학습 (손실별 최고 길이, dev 최고 epoch 수만큼 train 20,000건으로):")
        for r in final:
            name = f"dense_{r['loss']}_{r['item_len']}"
            status = "완료" if load_run(f"{name}_full") is not None else "아직"
            print(f"  {name}: {r['best_epoch']} epoch → outputs/submissions/{name}.csv ({status})")
        top = top_finalist(final)
        aug = load_run(f"dense_{top['loss']}_{top['item_len']}_aug")
        if aug is not None:
            aug_best, gain = augment_gain(top, aug)
            verdict = "채택 → full 재학습" if clears_min_gain(gain) else f"{MIN_GAIN} 미만 → 채택 안 함"
            print(f"\n② 증강 ({top['loss']} {top['item_len']}): R@10 {aug_best['recall@10']:.4f} "
                  f"(증강 없음 대비 {gain:+.4f}) → {verdict}")
        step = next_run()
        if step is None:
            print("\n모든 단계 완료")
        else:
            print(f"\n다음 실행 (scripts/dense_all.sh가 자동으로 함): python -m scripts.dense_train {' '.join(step[1])}")

    files = submission_files()
    if files:
        print(f"\nKaggle 제출 파일 {len(files)}개 (outputs/submissions/):")
        for f in files:
            print(f"  {f}")


if __name__ == "__main__":
    main()
