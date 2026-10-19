import pytest

from src.submission import validate_submission, write_submission

QIDS = ["TE00000", "TE00001"]
CATALOG = {f"I{i:05d}" for i in range(20)}


def _preds():
    return {
        "TE00000": [f"I{i:05d}" for i in range(10)],
        "TE00001": [f"I{i:05d}" for i in range(10, 20)],
    }


def test_roundtrip_passes(tmp_path):
    path = tmp_path / "sub.csv"
    write_submission(_preds(), QIDS, path)
    validate_submission(path, QIDS, CATALOG)  # 예외가 없으면 통과
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header == "query_id," + ",".join(f"item_id_{r}" for r in range(1, 11))


def test_wrong_order_fails(tmp_path):
    path = tmp_path / "sub.csv"
    write_submission(_preds(), QIDS[::-1], path)
    with pytest.raises(ValueError, match="순서"):
        validate_submission(path, QIDS, CATALOG)


def test_duplicate_items_fail(tmp_path):
    preds = _preds()
    preds["TE00000"][1] = preds["TE00000"][0]
    path = tmp_path / "sub.csv"
    write_submission(preds, QIDS, path)
    with pytest.raises(ValueError, match="서로 다른"):
        validate_submission(path, QIDS, CATALOG)


def test_unknown_item_fails(tmp_path):
    preds = _preds()
    preds["TE00001"][0] = "I99999"
    path = tmp_path / "sub.csv"
    write_submission(preds, QIDS, path)
    with pytest.raises(ValueError, match="카탈로그"):
        validate_submission(path, QIDS, CATALOG)


def test_write_rejects_wrong_length_without_creating_file(tmp_path):
    preds = _preds()
    preds["TE00000"] = preds["TE00000"][:9]
    path = tmp_path / "sub.csv"
    with pytest.raises(ValueError):
        write_submission(preds, QIDS, path)
    assert not path.exists()
