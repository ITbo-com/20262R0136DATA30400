import numpy as np
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification

from src.rerank import (fuse_rerank, fuse_rerank_run, item_tokens, joint_input, load_scores, minmax_rows, pad_pairs,
                        pair_inputs, pair_logits, save_scores, score, score_candidates, single_inputs, split_budget)
from tests.test_dense import StubTokenizer

SPECIAL = (1, 2, 3)   # [CLS], [SEP], 리뷰 구분자 "|"


def tiny_cross_encoder() -> BertForSequenceClassification:
    """다운로드 없이 만드는 아주 작은 점수 모델 (BERT 층 2개, 32차원, 점수 1개, 무작위 초기화).

    초기값 범위 0.2(기본 0.02), dropout 0: 기본값이면 점수가 처음 수십 step 동안 거의 0에 머물러
    장난감 학습 테스트(20 step)에서 손실이 내려가는 것을 볼 수 없다 (진짜 모델은 사전학습이 되어 있어 상관없음).
    """
    torch.manual_seed(42)
    config = BertConfig(vocab_size=40, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=64, num_labels=1, initializer_range=0.2,
                        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    return BertForSequenceClassification(config)


class TruncStub(StubTokenizer):
    """special token 없이도 max_length에서 자르는 가짜 토크나이저 (앞을 남긴다)."""

    def __call__(self, texts, add_special_tokens=True, truncation=False, max_length=None):
        out = super().__call__(texts, add_special_tokens=add_special_tokens)["input_ids"]
        if truncation and max_length:
            out = [ids[:max_length] for ids in out]
        return {"input_ids": out}


# ---------- 토큰 나누기 (스펙 4-1 예시 표 + 경계) ----------

@pytest.mark.parametrize("review_len, item_len, expected", [
    (120, 600, (120, 389)),   # 합쳐 읽기, 리뷰가 짧음 → 남는 자리를 상품이 씀
    (800, 150, (359, 150)),   # 합쳐 읽기, 상품이 짧음 → 남는 자리를 리뷰가 씀
    (800, 600, (256, 253)),   # 둘 다 김 → 기본 몫
    (60, 600, (60, 449)),     # 리뷰 하나씩, 보통 리뷰
    (400, 600, (256, 253)),   # 리뷰 하나씩, 긴 리뷰
    (400, 100, (400, 100)),   # 리뷰 하나씩, 긴 리뷰 + 짧은 상품
    (256, 253, (256, 253)),   # 경계: 정확히 기본 몫
    (256, 600, (256, 253)),
    (800, 253, (256, 253)),
])
def test_split_budget_matches_spec_table(review_len, item_len, expected):
    assert split_budget(review_len, item_len) == expected


# ---------- 입력 모양 ----------

def test_joint_input_keeps_everything_when_it_fits():
    ids, types = joint_input([[5], [6]], [9, 9], SPECIAL, max_len=16, review_share=6)
    assert ids == [1, 5, 3, 6, 2, 9, 9, 2]          # [CLS] r1 | r2 [SEP] 상품 [SEP]
    assert types == [0, 0, 0, 0, 0, 1, 1, 1]        # 첫 [SEP]까지 0, 상품과 마지막 [SEP]은 1


def test_joint_input_cuts_reviews_by_water_filling_and_item_from_the_end():
    # 내용 자리 13: 리뷰 쪽 12 → 몫 6 (구분자 2 + 리뷰 토큰 4 = [1, 1, 2]), 상품 10 → 7
    ids, types = joint_input([[5] * 4, [6] * 2, [7] * 4], [9] * 10, SPECIAL, max_len=16, review_share=6)
    assert ids == [1, 5, 3, 6, 3, 7, 7, 2] + [9] * 7 + [2]
    assert len(ids) == 16 and types == [0] * 8 + [1] * 8


def test_single_inputs_make_one_input_per_review():
    pairs = single_inputs([[5] * 10, [6]], [9] * 10, SPECIAL, max_len=16, review_share=6)
    assert pairs[0] == ([1] + [5] * 6 + [2] + [9] * 7 + [2], [0] * 8 + [1] * 8)       # 긴 리뷰: 6 / 7
    assert pairs[1] == ([1, 6, 2] + [9] * 10 + [2], [0] * 3 + [1] * 11)                # 짧은 리뷰: 상품을 전부


def test_pair_inputs_dispatches_by_layout():
    reviews, item = [[5], [6], [7]], [9]
    assert pair_inputs("joint", reviews, item, SPECIAL, 16, 6) == [joint_input(reviews, item, SPECIAL, 16, 6)]
    assert pair_inputs("single", reviews, item, SPECIAL, 16, 6) == single_inputs(reviews, item, SPECIAL, 16, 6)
    with pytest.raises(ValueError):
        pair_inputs("max", reviews, item, SPECIAL, 16, 6)


def test_item_tokens_have_no_special_tokens_and_keep_the_front():
    item = {"item_id": "I1", "title": "aa", "store": "b", "features": "ccc dddd"}   # "aa | b | ccc dddd"
    assert item_tokens(TruncStub(), [item], max_len=8) == [[102, 101, 101, 101, 103]]   # 8 − 3 = 5개


def test_inputs_never_exceed_max_len():
    # 리뷰 수·리뷰 길이·상품 길이(빈 것 포함)를 바꿔 가며: 입력 길이 ≤ max_len, ids와 types 길이가 같다
    for layout in ("joint", "single"):
        for n in (1, 5, 7):
            for r in (0, 1, 5, 40):
                for i in (0, 1, 13, 40):
                    for ids, types in pair_inputs(layout, [[5] * r] * n, [9] * i, SPECIAL, 16, 6):
                        assert len(ids) == len(types) <= 16


def test_bad_budget_settings_are_rejected():
    with pytest.raises(ValueError):
        split_budget(10, 10, max_len=16, review_share=14)                 # 몫 14 > 내용 자리 13
    with pytest.raises(ValueError):
        joint_input([], [9], SPECIAL, max_len=16, review_share=6)         # 리뷰 없음
    with pytest.raises(ValueError):
        joint_input([[5]] * 5, [9] * 20, SPECIAL, max_len=16, review_share=2)   # 몫 2 < 구분자 4개


# ---------- 점수 계산 ----------

PAIRS = [([1, 5, 6, 2, 9, 2], [0, 0, 0, 0, 1, 1]), ([1, 8, 2, 9, 2], [0, 0, 0, 1, 1]),
         ([1, 5, 2, 9, 9, 9, 9, 2], [0, 0, 0, 1, 1, 1, 1, 1]), ([1, 7, 2, 2], [0, 0, 0, 1])]


def test_pad_pairs_pads_ids_types_and_mask():
    ids, types, mask = pad_pairs([([1, 2, 3], [0, 0, 1]), ([4], [0])])
    assert ids.tolist() == [[1, 2, 3], [4, 0, 0]]
    assert types.tolist() == [[0, 0, 1], [0, 0, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_pair_logits_matches_the_model_forward():
    model = tiny_cross_encoder().eval()
    ids, types, mask = pad_pairs(PAIRS)
    with torch.no_grad():
        want = model(input_ids=ids, token_type_ids=types, attention_mask=mask).logits[:, 0]
        got = pair_logits(model, ids, types, mask)
    assert got.dtype == torch.float32 and torch.allclose(got, want, atol=1e-6)


def test_score_keeps_input_order_and_ignores_batch_size():
    model = tiny_cross_encoder().eval()
    with torch.no_grad():
        one_by_one = np.array([pair_logits(model, *pad_pairs([p])).item() for p in PAIRS])
    for batch_size in (1, 2, 3):
        assert np.allclose(score(model, PAIRS, batch_size=batch_size), one_by_one, atol=1e-5)


REVIEWS = [[[5, 6], [7]], [[8], [9, 10]]]        # 질의 2개, 리뷰 2개씩
ITEMS = [[11, 12], [13], [14, 15, 16]]           # catalog 행 0, 1, 2의 상품 토큰
CANDS = np.array([[2, 0], [1, 2]])               # 질의마다 후보 2개 (catalog 행 번호)


def test_score_candidates_single_is_the_mean_of_review_scores():
    model = tiny_cross_encoder()
    scores, per_review = score_candidates(model, REVIEWS, ITEMS, CANDS, "single", SPECIAL, max_len=32, review_share=8)
    assert scores.shape == (2, 2) and per_review.shape == (2, 2, 2)
    assert np.allclose(scores, per_review.mean(axis=2))
    want = score(model, single_inputs(REVIEWS[1], ITEMS[2], SPECIAL, 32, 8))   # 질의 1의 2번째 후보 = 상품 2
    assert np.allclose(per_review[1, 1], want, atol=1e-5)


def test_score_candidates_joint_scores_one_input_per_pair_in_any_chunk_size(monkeypatch):
    model = tiny_cross_encoder()
    scores, per_review = score_candidates(model, REVIEWS, ITEMS, CANDS, "joint", SPECIAL, max_len=32, review_share=8)
    assert per_review is None and scores.shape == (2, 2)
    assert np.isclose(scores[0, 0], score(model, [joint_input(REVIEWS[0], ITEMS[2], SPECIAL, 32, 8)])[0], atol=1e-5)
    monkeypatch.setattr("src.rerank.CHUNK_INPUTS", 1)                          # 질의 하나씩 묶어도 결과는 같다
    again, _ = score_candidates(model, REVIEWS, ITEMS, CANDS, "joint", SPECIAL, max_len=32, review_share=8)
    assert np.allclose(again, scores, atol=1e-5)


CANDS3 = np.array([[2, 0, 1], [1, 2, 0]])        # 질의 2개 × 후보 3개 × 리뷰 2개 → 후보 수 ≠ 리뷰 수 (축이 뒤바뀌면 드러남)


def test_score_candidates_single_keeps_candidate_and_review_order_in_any_chunk_size(monkeypatch):
    model = tiny_cross_encoder()

    def check():
        _, per_review = score_candidates(model, REVIEWS, ITEMS, CANDS3, "single", SPECIAL, max_len=32, review_share=8)
        assert per_review.shape == (2, 3, 2)
        for q in range(2):
            for c in range(3):    # [질의, 후보] 칸 = 그 후보 상품과 질의 리뷰들을 따로 채점한 값
                want = score(model, single_inputs(REVIEWS[q], ITEMS[CANDS3[q, c]], SPECIAL, 32, 8))
                assert np.allclose(per_review[q, c], want, atol=1e-5)

    check()
    monkeypatch.setattr("src.rerank.CHUNK_INPUTS", 1)     # 질의 하나씩 묶어도 같아야 한다
    check()


def test_pair_logits_stays_float32_under_bf16_autocast(monkeypatch):
    # CPU에서 bf16 autocast를 켜서 CUDA 경로를 흉내 낸다: .float()가 빠지면 classifier가 dtype 불일치로 죽는다
    monkeypatch.setattr("src.rerank.autocast", lambda device: torch.autocast("cpu", dtype=torch.bfloat16))
    model = tiny_cross_encoder().eval()
    ids, types, mask = pad_pairs(PAIRS)
    with torch.no_grad():
        want = model(input_ids=ids, token_type_ids=types, attention_mask=mask).logits[:, 0]
        got = pair_logits(model, ids, types, mask)
    assert got.dtype == torch.float32 and torch.allclose(got, want, atol=0.05)


def test_score_candidates_stops_on_non_finite_scores(monkeypatch):
    model = tiny_cross_encoder()
    monkeypatch.setattr("src.rerank.score", lambda model, pairs, *a, **k: np.full(len(pairs), np.nan, dtype=np.float32))
    with pytest.raises(RuntimeError):
        score_candidates(model, REVIEWS, ITEMS, CANDS, "joint", SPECIAL, max_len=32, review_share=8)


# ---------- 다시 줄 세우기 ----------

ROWS = np.array([[10, 11, 12, 13]])            # 후보 (하이브리드 순서)
HYB = np.array([[0.9, 0.8, 0.5, 0.1]])         # min-max → [1, 0.875, 0.5, 0]
CE = np.array([[1.0, 3.0, 3.0, -2.0]])         # min-max → [0.6, 1, 1, 0]


def test_minmax_rows_maps_each_row_to_zero_one():
    assert minmax_rows(np.array([[2.0, 2.0], [1.0, 3.0]])).tolist() == [[0.0, 0.0], [0.0, 1.0]]


def test_fuse_rerank_alpha_zero_keeps_the_hybrid_order():
    assert fuse_rerank(ROWS, HYB, CE, 0.0).tolist() == [[10, 11, 12, 13]]


def test_fuse_rerank_alpha_one_sorts_by_cross_encoder_and_breaks_ties_by_hybrid_rank():
    assert fuse_rerank(ROWS, HYB, CE, 1.0).tolist() == [[11, 12, 10, 13]]   # 11·12 동점 → 하이브리드 순위가 높은 11이 앞


def test_fuse_rerank_mixes_minmax_scores():
    # α = 0.5: 10 → 0.8, 11 → 0.9375, 12 → 0.75, 13 → 0
    assert fuse_rerank(ROWS, HYB, CE, 0.5).tolist() == [[11, 10, 12, 13]]
    with pytest.raises(ValueError):
        fuse_rerank(ROWS, HYB, CE, 1.5)
    with pytest.raises(ValueError):                       # 점수 표 모양이 후보와 다름
        fuse_rerank(ROWS, HYB, CE[:, :2], 1.0)
    # 2행: 위 행 + 둘째 행 (후보 20~23, 하이브리드 [0.4, 0.3, 0.2, 0.0] → min-max [1, 0.75, 0.5, 0],
    # CE [0, 4, 2, 1] → [0, 1, 0.5, 0.25]). α = 0.5 → [0.5, 0.875, 0.5, 0.125]
    # → 21이 1등, 20·22는 동점이라 하이브리드 순위가 높은 20이 앞, 마지막 23 → [21, 20, 22, 23]
    rows2 = np.vstack([ROWS, [[20, 21, 22, 23]]])
    hyb2 = np.vstack([HYB, [[0.4, 0.3, 0.2, 0.0]]])
    ce2 = np.vstack([CE, [[0.0, 4.0, 2.0, 1.0]]])
    assert fuse_rerank(rows2, hyb2, ce2, 0.5).tolist() == [[11, 10, 12, 13], [21, 20, 22, 23]]


def test_fuse_rerank_run_also_returns_the_fused_scores():
    rows, scores = fuse_rerank_run(ROWS, HYB, CE, 0.5)
    assert rows.tolist() == [[11, 10, 12, 13]]
    assert scores == pytest.approx(np.array([[0.9375, 0.8, 0.75, 0.0]]))   # 일대일 보정이 이 점수를 쓴다


# ---------- 점수 파일 ----------

def test_score_file_round_trip_and_mismatch_checks(tmp_path):
    cand = np.array([[5, 6, 7], [8, 9, 4]])
    path = tmp_path / "rerank_single_trainpart_dev.npz"
    save_scores(path, cand[:, :2], np.ones((2, 2)), ["q1", "q2"], np.zeros((2, 2, 5)))
    scores, per_review = load_scores(path, ["q1", "q2"], cand)
    assert scores.shape == (2, 2) and per_review.shape == (2, 2, 5)
    assert scores.dtype == np.float32 and np.array_equal(scores, np.ones((2, 2)))
    with pytest.raises(ValueError):
        load_scores(path, ["q2", "q1"], cand)              # 질의 순서가 다름
    with pytest.raises(ValueError):
        load_scores(path, ["q1", "q2"], cand[:, ::-1])     # 후보 파일이 바뀜
    with pytest.raises(ValueError):
        load_scores(path, ["q1", "q2"], cand[:, :1])       # 후보 파일이 채점한 깊이보다 얕음
    with pytest.raises(ValueError):
        load_scores(path, ["q1", "q2"], cand[:1])          # 후보 파일의 질의 수가 다름


def test_joint_score_file_has_no_review_scores(tmp_path):
    path = tmp_path / "rerank_joint_trainpart_dev.npz"
    save_scores(path, np.array([[1, 2]]), np.array([[0.5, 0.1]]), ["q1"])
    assert load_scores(path, ["q1"], np.array([[1, 2, 3]]))[1] is None


def test_save_scores_rejects_mismatched_shapes(tmp_path):
    with pytest.raises(ValueError):
        save_scores(tmp_path / "x.npz", np.zeros((2, 3)), np.zeros((2, 2)), ["a", "b"])
    with pytest.raises(ValueError):
        save_scores(tmp_path / "x.npz", np.zeros((2, 2)), np.zeros((2, 2)), ["a", "b"], np.zeros((2, 3, 5)))
