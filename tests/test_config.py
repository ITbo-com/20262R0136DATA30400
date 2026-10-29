from src.config import deep_update, load_config


def test_load_config_has_all_sections():
    cfg = load_config()
    for key in ["pool", "bm25", "category", "dense", "finetune", "candidates",
                "reranker", "ltr", "postprocess", "debug"]:
        assert key in cfg


def test_debug_overrides_merge_but_keep_other_values():
    cfg = load_config(debug=True)
    assert cfg["finetune"]["max_steps"] == 3
    assert cfg["finetune"]["lr"] == 2.0e-5


def test_deep_update_does_not_mutate_base():
    base = {"a": {"x": 1, "y": 2}}
    assert deep_update(base, {"a": {"x": 9}}) == {"a": {"x": 9, "y": 2}}
    assert base == {"a": {"x": 1, "y": 2}}
