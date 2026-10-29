import json

from src.pipeline import load_data


def make_fake_data(tmp_path, n_items=30):
    def dump(name, obj):
        (tmp_path / name).write_text(json.dumps(obj), encoding="utf-8")
    dump("catalog.json", [{"item_id": f"I{i:02d}", "title": f"item {i}", "store": "", "features": "",
                           "description": ""} for i in range(n_items)])
    dump("train_gold.json", [{"query_id": f"TR{i}", "item_id": f"I{i:02d}", "category_path": "A > B",
                              "reviews": [{"text": "x"}]} for i in range(10)])
    dump("test_queries.json", [{"query_id": f"TE{i}", "reviews": [{"text": "y"}]} for i in range(5)])
    return tmp_path


def test_load_data_splits_gold_and_pools(tmp_path):
    cfg = {"pool": {"exclude_train_items": True}}
    data = load_data(cfg, data_dir=make_fake_data(tmp_path), dev_ids=["TR8", "TR9"])
    assert data.query_ids("dev") == ["TR8", "TR9"]
    assert len(data.queries["trainpart"]) == 8
    assert data.gold_idx["dev"].tolist() == [8, 9]
    assert (data.gold_idx["test"] == -1).all()
    assert data.pools["test"].sum() == 20            # train 정답 10개 제외
    assert data.pools["dev"][8] and not data.pools["dev"][0]  # trainpart 정답만 제외
    assert data.pools["trainpart"].all()


def test_pool_exclusion_can_be_disabled(tmp_path):
    data = load_data({"pool": {"exclude_train_items": False}}, data_dir=make_fake_data(tmp_path), dev_ids=["TR9"])
    assert data.pools["test"].all() and data.pools["dev"].all()


def test_debug_subset_keeps_gold_items(tmp_path):
    cfg = {"pool": {"exclude_train_items": True},
           "debug": {"n_trainpart": 3, "n_dev": 1, "n_test": 2, "n_items": 6}}
    data = load_data(cfg, debug=True, data_dir=make_fake_data(tmp_path), dev_ids=["TR9"])
    assert len(data.item_ids) == 6
    assert (data.gold_idx["trainpart"] >= 0).all() and (data.gold_idx["dev"] >= 0).all()
    assert len(data.queries["test"]) == 2
