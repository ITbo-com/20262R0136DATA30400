import numpy as np
import torch

from src.dense import Encoder, encode, mean_pool, search


def test_mean_pool_ignores_padding():
    hidden = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    assert torch.allclose(mean_pool(hidden, torch.tensor([[1, 1, 0]])), torch.tensor([[2.0, 2.0]]))


def test_encode_shape_and_input_order_independent(tiny_bert):
    enc = Encoder(str(tiny_bert))
    texts = ["red apple", "car engine oil mug", "cup"]
    a = encode(enc, texts, max_tokens=16, batch_size=2)
    b = encode(enc, texts[::-1], max_tokens=16, batch_size=2)[::-1]
    assert a.shape == (3, 16) and np.allclose(a, b, atol=1e-5)


def test_encode_normalize_gives_unit_vectors(tiny_bert):
    e = encode(Encoder(str(tiny_bert)), ["red apple", "cup"], max_tokens=16, batch_size=2, normalize=True)
    assert np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-5)


def test_search_respects_mask():
    q = np.array([[1.0, 0.0]], np.float32)
    items = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], np.float32)
    idx, _ = search(q, items, np.array([False, True, True]), k=2)
    assert idx.tolist() == [[1, 2]]
