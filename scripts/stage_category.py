"""[C] 카테고리 분류기 학습·예측.

- 리뷰→카테고리: trainpart 질의 1.8만 건으로 학습
- 상품→카테고리: trainpart 정답 상품 1.8만 개의 메타데이터로 학습 → 5만 개 전체 예측
  (dev 정답 상품은 학습에서 뺀다. 넣으면 dev에서 카테고리 일치가 부풀려진다.)
저장: category.npz (query_dev, query_test, item, top)
실행: python -m scripts.stage_category [--debug] [--force]
"""
import numpy as np

from src.category import CategoryClassifier, top_level_matrix
from src.data import load_taxonomy
from src.pipeline import start_stage
from src.runs import log_metric
from src.text import item_text, query_text


def main() -> None:
    stage, _ = start_stage(__doc__)
    path = stage.cache_dir / "category.npz"
    if path.exists() and not stage.force:
        print("[category] 결과가 이미 있어 건너뜀 (다시 계산하려면 --force)")
        return
    cfg, data = stage.cfg["category"], stage.data
    taxonomy = load_taxonomy()
    kwargs = dict(max_features=cfg["max_features"], C=cfg["C"], max_iter=cfg["max_iter"])
    trainpart = data.queries["trainpart"]
    labels = [q["category_path"] for q in trainpart]
    item_texts = [item_text(it) for it in data.catalog]

    query_clf = CategoryClassifier(taxonomy, **kwargs).fit([query_text(q["reviews"]) for q in trainpart], labels)
    item_clf = CategoryClassifier(taxonomy, **kwargs).fit(
        [item_texts[j] for j in data.gold_idx["trainpart"]], labels)
    probs = {f"query_{s}": query_clf.predict_proba([query_text(q["reviews"]) for q in data.queries[s]])
             for s in ("dev", "test")}
    probs["item"] = item_clf.predict_proba(item_texts)

    # 보고서용: dev에서 각 분류기의 정확도
    col = {c: i for i, c in enumerate(taxonomy)}
    dev_labels = np.array([col[q["category_path"]] for q in data.queries["dev"]])
    accs = {"query_acc": (probs["query_dev"].argmax(1) == dev_labels).mean(),
            "item_acc": (probs["item"][data.gold_idx["dev"]].argmax(1) == dev_labels).mean()}
    for name, value in accs.items():
        print(f"[category] dev {name} = {value:.4f}")
        log_metric(stage.root / "metrics.json", f"category/dev_{name}", value)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, top=top_level_matrix(taxonomy), **probs)
    print(f"[category] 저장: {path}")


if __name__ == "__main__":
    main()
