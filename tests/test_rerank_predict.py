from scripts.rerank_predict import kaggle_alphas


def test_kaggle_alphas_always_writes_cross_encoder_alone_and_fused_only_in_between():
    assert kaggle_alphas(0.7) == {False: 1.0, True: 0.7}
    assert kaggle_alphas(1.0) == {False: 1.0}      # 고른 α = 1 → 같은 파일
    assert kaggle_alphas(0.0) == {False: 1.0}      # 고른 α = 0 → 하이브리드 파일과 같음
