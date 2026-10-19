import random

import numpy as np
import torch

from src.utils import PROJECT_ROOT, get_data_dir, set_seed


def test_set_seed_reproducible():
    set_seed(42)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    set_seed(42)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b


def test_get_data_dir_default(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    assert get_data_dir() == PROJECT_ROOT / "project_release"


def test_get_data_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert get_data_dir() == tmp_path
