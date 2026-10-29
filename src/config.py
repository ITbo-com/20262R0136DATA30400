"""configs/solution.yaml 로드. --debug면 debug.overrides 값을 덮어쓴다."""
import copy
from pathlib import Path

import yaml

from src.utils import PROJECT_ROOT

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "solution.yaml"


def deep_update(base: dict, override: dict) -> dict:
    """중첩 dict를 재귀적으로 덮어쓴 새 dict (base는 바꾸지 않음)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Path | str = DEFAULT_CONFIG, debug: bool = False) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return deep_update(cfg, cfg["debug"]["overrides"]) if debug else cfg
