"""프로젝트 전체에서 쓰는 경로, 상수, 시드 고정 함수."""
import os
import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
SPLITS_DIR = PROJECT_ROOT / "splits"
STUDENT_ID = "2022100114"
SEED = 42
TOP_K = 10


def get_data_dir() -> Path:
    """데이터 폴더 경로. 환경변수 DATA_DIR가 있으면 그 값을 우선 사용 (Colab/SageMaker용)."""
    env = os.environ.get("DATA_DIR")
    return Path(env) if env else PROJECT_ROOT / "project_release"


def set_seed(seed: int = SEED) -> None:
    """과제 요구사항: Python, NumPy, PyTorch 시드를 모두 고정."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def require(path: Path, how: str) -> Path:
    """필요한 파일·폴더가 없으면 무엇을 먼저 실행할지 알려 주고 멈춘다 (exit 1)."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"필요한 파일이 없음: {path}\n먼저 실행: {how}")
    return path
