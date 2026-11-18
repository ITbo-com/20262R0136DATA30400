"""configs/solution.yaml 로드. 다른 파일은 그 위에 덮어쓰고, --debug면 debug.overrides 값을 덮어쓴다."""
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


def _read(path: Path | str) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(path: Path | str = DEFAULT_CONFIG, debug: bool = False) -> dict:
    """다른 설정 파일(예: solution_l4.yaml)은 solution.yaml 위에 덮어쓴다 → 새로 생긴 키가 없어도 동작."""
    cfg = _read(path)
    if Path(path).resolve() != DEFAULT_CONFIG.resolve():
        cfg = deep_update(_read(DEFAULT_CONFIG), cfg)
    return deep_update(cfg, cfg["debug"]["overrides"]) if debug else cfg
