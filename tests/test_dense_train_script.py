import json
from pathlib import Path

import numpy as np
import pytest

from scripts.dense_train import run_name, save_json, write_test_submission


def test_run_name_encodes_settings():
    assert run_name("listwise", 512, augment=False, debug=False) == "dense_listwise_512"
    assert run_name("pointwise", 256, augment=True, debug=True) == "dense_pointwise_256_aug_debug"


def test_write_test_submission_writes_validated_top10(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.dense_train.OUTPUT_DIR", tmp_path)
    id_list = [f"I{i:02d}" for i in range(12)]
    item_embs = np.eye(12, dtype=np.float32)                     # 상품 i = i번째 축
    q_embs = np.array([np.arange(12)[::-1], np.arange(12)], dtype=np.float32)   # 질의 0은 I00, 질의 1은 I11이 1등
    test = [{"query_id": "TE0"}, {"query_id": "TE1"}]
    path = write_test_submission(q_embs, item_embs, test, id_list, "toy")
    rows = path.read_text(encoding="utf-8").splitlines()
    assert path == tmp_path / "submissions" / "toy.csv"
    assert rows[1].split(",")[:3] == ["TE0", "I00", "I01"]
    assert rows[2].split(",")[:3] == ["TE1", "I11", "I10"]


def test_save_json_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "sub" / "m.json"
    save_json(path, {"a": 1})
    save_json(path, {"a": 2})                                    # 덮어쓰기
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 2}
    assert not list(path.parent.glob("*.partial"))

    def broken_write(self, data, *args, **kwargs):               # 절반만 쓰고 죽는다
        Path.write_bytes(self, data.encode("utf-8")[:3])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", broken_write)
    with pytest.raises(OSError):
        save_json(path, {"a": 3})                                # 기존 파일은 그대로, 임시 파일은 남지 않음
    assert json.loads(path.read_bytes().decode("utf-8")) == {"a": 2}
    other = tmp_path / "new.json"
    with pytest.raises(OSError):
        save_json(other, {"a": 3})
    assert not other.exists() and not list(tmp_path.glob("*.partial"))
