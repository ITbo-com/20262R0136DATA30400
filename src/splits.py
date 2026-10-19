"""학습 데이터에서 로컬 평가용 dev split(모의고사)을 떼어내고 저장/로드."""
import random
from pathlib import Path

from src.utils import SEED, SPLITS_DIR

DEV_SPLIT_PATH = SPLITS_DIR / "dev_query_ids.txt"
N_DEV = 2000


def make_dev_split(train_query_ids: list[str], n_dev: int = N_DEV, seed: int = SEED) -> list[str]:
    """정렬된 목록에서 뽑아 입력 순서와 무관하게 항상 같은 결과가 나오게 한다."""
    rng = random.Random(seed)
    return sorted(rng.sample(sorted(train_query_ids), n_dev))


def save_dev_query_ids(query_ids: list[str], path: Path = DEV_SPLIT_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(query_ids) + "\n", encoding="utf-8", newline="\n")


def load_dev_query_ids(path: Path = DEV_SPLIT_PATH) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]
