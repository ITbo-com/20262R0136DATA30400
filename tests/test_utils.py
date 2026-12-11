import random

import numpy as np
import pytest
import torch

from src.utils import PROJECT_ROOT, get_data_dir, require, set_seed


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


def test_require_returns_existing_path(tmp_path):
    assert require(tmp_path, "아무것도") == tmp_path


def test_require_stops_with_what_to_run_first(tmp_path):
    with pytest.raises(SystemExit, match="python -m scripts.make_runs"):
        require(tmp_path / "없는파일.npz", "python -m scripts.make_runs")
