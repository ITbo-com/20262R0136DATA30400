import numpy as np
import pytest

from src.fusion import convex, fuse_pair, rrf

# 스펙 6-2, 6-3의 손계산 예. 상품 행 번호: P = 0, Q = 1, R = 2, 나머지 3~7은 한 순위표에만 낮게 나오는 상품
P, Q, R = 0, 1, 2


def as_run(rows, scores):
    """질의 1개짜리 순위표 (rows, scores)."""
    return np.array([rows]), np.array([scores], dtype=np.float32)


def scores_of(fused) -> dict[int, float]:
    """합친 결과 (질의 1개) → {상품 행 번호: 점수}."""
    rows, scores = fused
    return dict(zip(rows[0].tolist(), scores[0].tolist()))


def random_run(seed: int, n_queries: int = 5, depth: int = 10, n_items: int = 50):
    """질의마다 서로 다른 상품 depth개 + 내림차순 점수 (동점 없음)."""
    rng = np.random.default_rng(seed)
    rows = np.stack([rng.permutation(n_items)[:depth] for _ in range(n_queries)])
    scores = -np.sort(-rng.random((n_queries, depth)), axis=1)
    return rows, scores


BM25_RUN = as_run([P, 3, Q, 4], [4, 3, 2, 1])    # P 1등, Q 3등
DENSE_RUN = as_run([R, 5, 6, Q], [4, 3, 2, 1])   # R 1등, Q 4등, P 없음


# ---------- 가중 RRF ----------

def test_rrf_matches_hand_calculation():
    fused = rrf([BM25_RUN, DENSE_RUN], [0.3, 0.7], k=60, top=7, n_items=7)
    s = scores_of(fused)
    assert s[P] == pytest.approx(0.3 / 61)
    assert s[Q] == pytest.approx(0.3 / 63 + 0.7 / 64)
    assert s[R] == pytest.approx(0.7 / 61)
    assert fused[0][0, :2].tolist() == [Q, R]   # 양쪽에 다 나온 Q가 1위, Dense 1등 R이 2위


def test_rrf_small_k_trusts_top_ranks():
    # k = 1, 같은 가중치: 1등 몫이 커서 한쪽 1등 P가 양쪽 3·4등 Q를 이긴다
    s = scores_of(rrf([BM25_RUN, DENSE_RUN], [0.5, 0.5], k=1, top=7, n_items=7))
    assert s[P] == pytest.approx(0.5 / 2)
    assert s[Q] == pytest.approx(0.5 / 4 + 0.5 / 5)
    assert s[P] > s[Q]


def test_rrf_with_one_weight_reproduces_that_run():
    bm25, dense = random_run(1), random_run(2)
    assert np.array_equal(rrf([bm25, dense], [0, 1], k=60, top=10, n_items=50)[0], dense[0])
    assert np.array_equal(rrf([bm25, dense], [1, 0], k=60, top=10, n_items=50)[0], bm25[0])


def test_rrf_depends_only_on_weight_ratio():
    bm25, dense = random_run(1), random_run(2)
    a = rrf([bm25, dense], [0.3, 0.7], k=60, top=20, n_items=50)
    b = rrf([bm25, dense], [3, 7], k=60, top=20, n_items=50)
    assert np.array_equal(a[0], b[0])


def test_rrf_combines_three_runs():
    # k = 1: 1등 몫 1/2, 2등 몫 1/3, 가중치 1/3씩
    runs = [as_run([0, 1], [2, 1]), as_run([0, 2], [2, 1]), as_run([2, 1], [2, 1])]
    rows, scores = rrf(runs, [1, 1, 1], k=1, top=3, n_items=3)
    assert rows.tolist() == [[0, 2, 1]]
    assert scores[0].tolist() == pytest.approx([1 / 3, 5 / 18, 2 / 9])


def test_batching_does_not_change_fusion():
    bm25, dense = random_run(1), random_run(2)
    a = rrf([bm25, dense], [0.3, 0.7], k=60, top=20, n_items=50, batch_size=2)
    b = rrf([bm25, dense], [0.3, 0.7], k=60, top=20, n_items=50)
    assert np.array_equal(a[0], b[0])


def test_rrf_breaks_exact_ties_by_row_number():
    # α = 0.5: BM25에만 있는 1등(5)과 Dense에만 있는 1등(3)은 점수가 정확히 같다 → 행 번호가 작은 쪽이 앞
    bm25 = as_run([5, 1], [2, 1])
    dense = as_run([3, 0], [2, 1])
    rows, _ = rrf([bm25, dense], [0.5, 0.5], k=60, top=4, n_items=6)
    assert rows.tolist() == [[3, 5, 0, 1]]


# ---------- CC (min-max 정규화 점수의 가중합) ----------

def test_convex_matches_hand_calculation():
    # 스펙 6-3: BM25 P 52(1등), Q 40(3등), 꼴찌 10 / Dense R 310(1등), Q 300(4등), 꼴찌 200
    bm25 = as_run([P, 3, Q, 4], [52, 45, 40, 10])
    dense = as_run([R, 5, 6, Q, 7], [310, 305, 302, 300, 200])
    fused = convex([bm25, dense], [0.3, 0.7], top=8, n_items=8)
    s = scores_of(fused)
    assert s[P] == pytest.approx(0.3 * 1.0)
    assert s[Q] == pytest.approx(0.3 * 30 / 42 + 0.7 * 100 / 110)
    assert s[R] == pytest.approx(0.7 * 1.0)
    assert fused[0][0, :2].tolist() == [Q, R]


def test_convex_with_one_weight_reproduces_that_run():
    bm25, dense = random_run(1), random_run(2)
    # 꼴찌(10등)는 정규화하면 0 → 순위표 밖 상품과 동점이라 9등까지만 비교
    assert np.array_equal(convex([bm25, dense], [0, 1], top=10, n_items=50)[0][:, :9], dense[0][:, :9])
    assert np.array_equal(convex([bm25, dense], [1, 0], top=10, n_items=50)[0][:, :9], bm25[0][:, :9])


def test_convex_gives_zero_to_run_with_equal_scores():
    # Dense 점수가 모두 같으면 최대 = 최소 → 그 순위표의 몫은 0 (0으로 나누지 않음)
    bm25 = as_run([P, Q], [2, 1])
    flat = as_run([R, 3], [5, 5])
    s = scores_of(convex([bm25, flat], [0.5, 0.5], top=4, n_items=4))
    assert s == pytest.approx({P: 0.5, Q: 0.0, R: 0.0, 3: 0.0})


# ---------- 잘못된 입력 ----------

@pytest.mark.parametrize("call", [
    lambda: rrf([BM25_RUN, DENSE_RUN], [1.0], k=60, top=5, n_items=7),          # 가중치 개수 불일치
    lambda: rrf([BM25_RUN, DENSE_RUN], [-0.1, 1.1], k=60, top=5, n_items=7),    # 음수 가중치
    lambda: rrf([BM25_RUN, DENSE_RUN], [0, 0], k=60, top=5, n_items=7),         # 가중치 합 0
    lambda: rrf([BM25_RUN, DENSE_RUN], [0.5, 0.5], k=-1, top=5, n_items=7),     # 음수 k
    lambda: convex([BM25_RUN, DENSE_RUN], [0.5, 0.5], top=8, n_items=7),        # top > 상품 수
    lambda: convex([BM25_RUN, random_run(1)], [0.5, 0.5], top=5, n_items=50),   # 질의 수 불일치
    lambda: fuse_pair(BM25_RUN, DENSE_RUN, "rrf", alpha=0.5, k=None, top=5, n_items=7),   # RRF인데 k 없음
])
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()


# ---------- BM25 + Dense 두 개 합치기 ----------

@pytest.mark.parametrize("method", ["rrf", "cc"])
def test_fuse_pair_alpha_is_dense_weight(method):
    bm25, dense = random_run(1), random_run(2)
    only_dense = fuse_pair(bm25, dense, method, alpha=1.0, k=60, top=10, n_items=50)
    only_bm25 = fuse_pair(bm25, dense, method, alpha=0.0, k=60, top=10, n_items=50)
    assert np.array_equal(only_dense[0][:, :9], dense[0][:, :9])
    assert np.array_equal(only_bm25[0][:, :9], bm25[0][:, :9])


def test_fuse_pair_rejects_unknown_method_and_bad_alpha():
    bm25, dense = random_run(1), random_run(2)
    with pytest.raises(ValueError):
        fuse_pair(bm25, dense, "borda", alpha=0.5, k=60, top=10, n_items=50)
    with pytest.raises(ValueError):
        fuse_pair(bm25, dense, "rrf", alpha=1.5, k=60, top=10, n_items=50)
