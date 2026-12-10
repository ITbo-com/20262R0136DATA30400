from scripts.bm25_tune import choose

A = {"k1": 1.2, "b": 0.75}
B = {"k1": 3.0, "b": 1.0}


def test_choose_switches_when_gain_is_large():
    results = [{"params": A, "recall@10": 0.40}, {"params": B, "recall@10": 0.45}]
    assert choose(results, current=A) == B


def test_choose_keeps_current_when_gain_is_tiny():
    # 0.003 차이는 dev 2,000건에서 우연일 수 있다 → 현재 설정 유지
    results = [{"params": A, "recall@10": 0.400}, {"params": B, "recall@10": 0.403}]
    assert choose(results, current=A) == A
