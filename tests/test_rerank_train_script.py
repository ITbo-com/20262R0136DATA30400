import pytest

from scripts.rerank_files import train_metrics_path
from scripts.rerank_train import full_epochs


def test_full_epochs_reads_the_best_trainpart_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.rerank_files.OUTPUT_DIR", tmp_path)
    with pytest.raises(SystemExit, match="--data trainpart"):
        full_epochs("joint", debug=False)                        # trainpart 학습 기록이 없으면 멈춘다
    path = train_metrics_path("joint", "trainpart", False)
    path.parent.mkdir(parents=True)
    path.write_text('{"best_epoch": 1}', encoding="utf-8")
    assert full_epochs("joint", debug=False) == 1
