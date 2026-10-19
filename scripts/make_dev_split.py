"""train_gold.json에서 dev split 2,000건을 뽑아 splits/dev_query_ids.txt로 저장.

실행: python -m scripts.make_dev_split
"""
from src.data import load_train
from src.splits import DEV_SPLIT_PATH, make_dev_split, save_dev_query_ids


def main() -> None:
    train_ids = [q["query_id"] for q in load_train()]
    dev_ids = make_dev_split(train_ids)
    save_dev_query_ids(dev_ids)
    print(f"dev {len(dev_ids):,}건 / train 전체 {len(train_ids):,}건 → {DEV_SPLIT_PATH}")


if __name__ == "__main__":
    main()
