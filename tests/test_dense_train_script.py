from scripts.dense_train import run_name


def test_run_name_encodes_settings():
    assert run_name("listwise", 512, augment=False, debug=False) == "dense_listwise_512"
    assert run_name("pointwise", 256, augment=True, debug=True) == "dense_pointwise_256_aug_debug"
