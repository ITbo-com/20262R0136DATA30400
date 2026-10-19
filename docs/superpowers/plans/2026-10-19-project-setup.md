# Project Setup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reproducible repo skeleton + shared utilities (data loading, text cleaning, seeding, Recall@10, submission I/O, dev split) proven end-to-end by a random baseline, pushed to a private GitHub repo.

**Architecture:** Logic lives in `src/` (importable, unit-tested); `scripts/` are thin `python -m` entry points; `run_all.sh` is the single reproduction entry; `notebooks/launcher.ipynb` runs the same scripts on Colab/SageMaker.

**Tech Stack:** Python 3.11 (conda env `bda-final`), numpy, pandas, torch (CPU locally), tqdm, pyyaml, pytest. Git Bash on Windows.

**Spec:** `docs/superpowers/specs/2026-10-19-project-setup-design.md`

**Conventions for every task:**
- Repo root: `C:/Users/inbo2/Desktop/school/26-2/big_data_analytics/assignment/final_project` (all commands run from here).
- `PY=/c/Users/inbo2/anaconda3/envs/bda-final/python.exe`; always run with `PYTHONUTF8=1` (console is cp949).
- Commit messages: `{type}: description` + blank line + `Co-Authored-By: Claude <noreply@anthropic.com>` (user approved for this setup).
- Code comments in Korean.

---

### Task 1: Environment and scaffold

**Files:**
- Create: `requirements.txt`, `.gitignore`, `.gitattributes`, `pytest.ini`, `CLAUDE.md`
- Create: `src/__init__.py`, `scripts/__init__.py`, `tests/__init__.py` (empty)

- [ ] **Step 1: Create conda env**

Run: `conda create -n bda-final -c conda-forge --override-channels python=3.11 -y`
Expected: env created at `C:\Users\inbo2\anaconda3\envs\bda-final`.

- [ ] **Step 2: Install packages (CPU torch locally)**

```bash
$PY -m pip install --upgrade pip
$PY -m pip install torch --index-url https://download.pytorch.org/whl/cpu
$PY -m pip install numpy pandas tqdm pyyaml pytest
```

- [ ] **Step 3: Pin versions into requirements.txt**

```bash
$PY -m pip freeze | grep -iE '^(numpy|pandas|torch|tqdm|pyyaml|pytest)==' | sed 's/+cpu//' > requirements.txt
cat requirements.txt
```
Expected: 6 lines, each `name==version`, no `+cpu`.

- [ ] **Step 4: Write `.gitignore`**

```gitignore
# 데이터 (공식 배포 폴더) 및 과제 설명 파일
project_release/
final_project*.pdf
final_project_ko.md

# 결과물, 모델 가중치
outputs/
*.pt
*.bin
*.safetensors

# Python / Jupyter / 테스트 캐시
__pycache__/
*.pyc
.ipynb_checkpoints/
.pytest_cache/

# 비밀 정보
.env
```

- [ ] **Step 5: Write `.gitattributes`**

```gitattributes
* text=auto
# 셸 스크립트는 Linux(Colab/SageMaker)에서 돌아가야 하므로 항상 LF
*.sh text eol=lf
```

- [ ] **Step 6: Write `pytest.ini`**

```ini
[pytest]
pythonpath = .
testpaths = tests
```

- [ ] **Step 7: Write `CLAUDE.md`**

```markdown
# DATA304 Final Project — Review→Product Retrieval

Given 5 reviews of one product, return top-10 item_ids from a 50K catalog. Metric: Recall@10 (Kaggle, private LB). Deadline 2026-12-19 23:59 KST.

## Hard rules (violation = 0 points)
- Pipeline must never send review text (or summaries/rewrites) to any LLM — no LLM preprocessing. Claude reading reviews while coding is fine.
- External LLM API: GPT-4o mini only, ≤1,000 calls total, non-review inputs only; log every prompt/response to a file for submission.
- No data beyond `project_release/`. Pretrained models must not be fine-tuned on Amazon product data — check model cards.
- Seed 42 via `src.utils.set_seed`.

## Conventions
- Run from repo root: `python -m scripts.<name>`; tests: `python -m pytest`.
- Data: `project_release/` (override with env `DATA_DIR`). Outputs: `outputs/` (gitignored).
- Local eval: `splits/dev_query_ids.txt` (2,000 held-out train queries); train on the other 18,000.
- Submission: `outputs/2022100114_final.csv` (`query_id,item_id_1..item_id_10`, test order). Always `validate_submission`.
- `run_all.sh` must reproduce the best Kaggle submission end-to-end with no edits.
- Windows console is cp949: use `PYTHONUTF8=1`.
- Code comments in Korean; README in English.
- Report must compare BM25, dense retrieval, and LTR fine-tuning (Kaggle Recall@10 each).

## Compute
Local MX450 2GB = dev only. GPU: Colab, or school SageMaker 24GB with a 38h total budget (stop when idle). Use `notebooks/launcher.ipynb`.
```

- [ ] **Step 8: Create empty package files and verify pytest runs**

```bash
mkdir -p src scripts tests && touch src/__init__.py scripts/__init__.py tests/__init__.py
PYTHONUTF8=1 $PY -m pytest
```
Expected: `no tests ran` (exit code 5).

- [ ] **Step 9: Commit**

```bash
git add requirements.txt .gitignore .gitattributes pytest.ini CLAUDE.md src/__init__.py scripts/__init__.py tests/__init__.py
git status --short   # project_release/, PDFs must NOT appear as staged
git commit -F - <<'EOF'
chore: scaffold project structure and environment

Co-Authored-By: Claude <noreply@anthropic.com>
EOF
```

---

### Task 2: `src/utils.py` (paths, constants, seed)

**Files:**
- Create: `src/utils.py`
- Test: `tests/test_utils.py`

- [ ] **Step 1: Write failing tests**

```python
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
```

- [ ] **Step 2: Run, expect FAIL**

Run: `PYTHONUTF8=1 $PY -m pytest tests/test_utils.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.utils'`.

- [ ] **Step 3: Implement**

```python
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
```

- [ ] **Step 4: Run, expect PASS**

Run: `PYTHONUTF8=1 $PY -m pytest tests/test_utils.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit** — `feat: add path constants and seed utility` (files: `src/utils.py tests/test_utils.py`).

---

### Task 3: `src/data.py` (loaders + clean_text)

**Files:**
- Create: `src/data.py`
- Test: `tests/test_data.py`

- [ ] **Step 1: Write failing tests**

```python
import json

from src.data import clean_text, load_catalog, load_taxonomy, load_test, load_train


def test_clean_text_replaces_br_with_space():
    assert clean_text("Great.<br /><br />Works well") == "Great. Works well"


def test_clean_text_strips_other_tags():
    assert clean_text("<b>Bold</b> text") == "Bold text"


def test_clean_text_unescapes_entities():
    assert clean_text("Tom &amp; Jerry &quot;cup&quot;") == 'Tom & Jerry "cup"'


def test_clean_text_keeps_escaped_angle_brackets():
    # 태그 제거가 엔티티 복원보다 먼저여야 원래 글자가 지워지지 않는다
    assert clean_text("x &lt; y &gt; z") == "x < y > z"


def test_clean_text_removes_video_marker():
    assert clean_text("Nice [[VIDEOID:abc123def]] mug") == "Nice mug"


def test_clean_text_collapses_whitespace():
    assert clean_text("  a \n\t b  ") == "a b"


def _write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def test_loaders_read_utf8_json(tmp_path):
    _write_json(tmp_path / "catalog.json", [
        {"item_id": "I00000", "title": "Café mug", "store": "", "features": "", "description": ""}])
    _write_json(tmp_path / "train_gold.json", [
        {"query_id": "TR00000", "item_id": "I00000", "category_path": "A > B > C > D", "reviews": []}])
    _write_json(tmp_path / "test_queries.json", [{"query_id": "TE00000", "reviews": []}])
    assert load_catalog(tmp_path)[0]["title"] == "Café mug"
    assert load_train(tmp_path)[0]["item_id"] == "I00000"
    assert load_test(tmp_path)[0]["query_id"] == "TE00000"


def test_load_taxonomy_skips_blank_lines(tmp_path):
    (tmp_path / "category_taxonomy.txt").write_text(
        "Bath > A > B > C\n\nHome Décor Products > X > Y > Z\n", encoding="utf-8")
    assert load_taxonomy(tmp_path) == ["Bath > A > B > C", "Home Décor Products > X > Y > Z"]
```

- [ ] **Step 2: Run, expect FAIL**

Run: `PYTHONUTF8=1 $PY -m pytest tests/test_data.py -v`
Expected: FAIL — `No module named 'src.data'`.

- [ ] **Step 3: Implement**

```python
"""데이터 파일 로딩과 리뷰 텍스트 정리."""
import html
import json
import re
from pathlib import Path

from src.utils import get_data_dir

_TAG_RE = re.compile(r"<[^>]+>")
_VIDEO_RE = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_SPACE_RE = re.compile(r"\s+")


def _resolve(name: str, data_dir: Path | None) -> Path:
    return Path(data_dir or get_data_dir()) / name


def _load_json(name: str, data_dir: Path | None) -> list[dict]:
    with _resolve(name, data_dir).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_catalog(data_dir: Path | None = None) -> list[dict]:
    """상품 5만 개 메타데이터 (item_id, title, store, features, description)."""
    return _load_json("catalog.json", data_dir)


def load_train(data_dir: Path | None = None) -> list[dict]:
    """학습 인스턴스 2만 건 (query_id, item_id, category_path, reviews)."""
    return _load_json("train_gold.json", data_dir)


def load_test(data_dir: Path | None = None) -> list[dict]:
    """테스트 인스턴스 19,858건 (query_id, reviews)."""
    return _load_json("test_queries.json", data_dir)


def load_taxonomy(data_dir: Path | None = None) -> list[str]:
    """카테고리 경로 500개 ("상위 > ... > 리프" 형식)."""
    with _resolve("category_taxonomy.txt", data_dir).open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def clean_text(text: str) -> str:
    """HTML 태그·VIDEOID 마커 제거 → 엔티티 복원 → 공백 정리.

    태그를 엔티티 복원보다 먼저 지워야 "&lt;" 같은 원래 글자가 태그로 오인되지 않는다.
    대소문자·불용어 처리는 방법마다 다르므로 여기서 하지 않는다.
    """
    text = _TAG_RE.sub(" ", text)
    text = _VIDEO_RE.sub(" ", text)
    text = html.unescape(text)
    return _SPACE_RE.sub(" ", text).strip()
```

- [ ] **Step 4: Run, expect PASS**

Run: `PYTHONUTF8=1 $PY -m pytest tests/test_data.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit** — `feat: add data loaders and review text cleaning` (files: `src/data.py tests/test_data.py`).

---

### Task 4: `src/evaluate.py` (Recall@k)

**Files:**
- Create: `src/evaluate.py`
- Test: `tests/test_evaluate.py`

- [ ] **Step 1: Write failing tests**

```python
import pytest

from src.evaluate import recall_at_k

GOLD = {"q1": "I1", "q2": "I2"}


def test_all_correct_is_one():
    assert recall_at_k({"q1": ["I1"], "q2": ["I9", "I2"]}, GOLD) == 1.0


def test_all_wrong_is_zero():
    assert recall_at_k({"q1": ["I9"], "q2": ["I8"]}, GOLD) == 0.0


def test_partial():
    assert recall_at_k({"q1": ["I1"], "q2": ["I8"]}, GOLD) == 0.5


def test_hit_beyond_k_not_counted():
    assert recall_at_k({"q1": ["I9", "I1"], "q2": ["I2"]}, GOLD, k=1) == 0.5


def test_missing_prediction_raises():
    with pytest.raises(KeyError):
        recall_at_k({"q1": ["I1"]}, GOLD)


def test_extra_predictions_ignored():
    assert recall_at_k({"q1": ["I1"], "q2": ["I2"], "q3": ["I3"]}, GOLD) == 1.0
```

- [ ] **Step 2: Run, expect FAIL** — `PYTHONUTF8=1 $PY -m pytest tests/test_evaluate.py -v` → `No module named 'src.evaluate'`.

- [ ] **Step 3: Implement**

```python
"""과제 공식 지표 Recall@k."""
from src.utils import TOP_K


def recall_at_k(predictions: dict[str, list[str]], gold: dict[str, str], k: int = TOP_K) -> float:
    """gold의 각 query에 대해 상위 k개 예측 안에 정답이 있는 비율.

    예측이 빠진 query가 있으면 KeyError — 조용히 0점 처리해 실수를 숨기지 않기 위함.
    """
    missing = [qid for qid in gold if qid not in predictions]
    if missing:
        raise KeyError(f"예측이 없는 query {len(missing)}개 (예: {missing[:3]})")
    hits = sum(gold[qid] in predictions[qid][:k] for qid in gold)
    return hits / len(gold)
```

- [ ] **Step 4: Run, expect PASS** — 6 passed.

- [ ] **Step 5: Commit** — `feat: add Recall@k evaluator` (files: `src/evaluate.py tests/test_evaluate.py`).

---

### Task 5: `src/submission.py` (write + validate CSV)

**Files:**
- Create: `src/submission.py`
- Test: `tests/test_submission.py`

- [ ] **Step 1: Write failing tests**

```python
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
```

- [ ] **Step 2: Run, expect FAIL** — `No module named 'src.submission'`.

- [ ] **Step 3: Implement**

```python
"""Kaggle 제출 CSV 작성과 형식 검사 (공식 dummy_baseline.ipynb의 검사 항목과 동일)."""
import csv
from pathlib import Path

from src.utils import TOP_K

FIELDNAMES = ["query_id"] + [f"item_id_{rank}" for rank in range(1, TOP_K + 1)]


def write_submission(predictions: dict[str, list[str]], query_ids: list[str], path: Path) -> None:
    """query_ids 순서대로 기록. 개수가 틀린 query가 있으면 파일을 만들기 전에 ValueError."""
    for qid in query_ids:
        if len(predictions[qid]) != TOP_K:
            raise ValueError(f"{qid}: 상품이 {len(predictions[qid])}개 (필요: {TOP_K}개)")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDNAMES)
        for qid in query_ids:
            writer.writerow([qid, *predictions[qid]])


def validate_submission(path: Path, query_ids: list[str], catalog_ids: set[str]) -> None:
    """형식이 하나라도 어긋나면 ValueError."""
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    if header != FIELDNAMES:
        raise ValueError(f"헤더 불일치: {header}")
    if len(rows) != len(query_ids):
        raise ValueError(f"행 수 불일치: {len(rows)} (필요: {len(query_ids)})")
    if [row[0] for row in rows] != list(query_ids):
        raise ValueError("query_id 순서가 test_queries.json과 다름")
    for row in rows:
        items = row[1:]
        if len(items) != TOP_K or len(set(items)) != TOP_K:
            raise ValueError(f"{row[0]}: 서로 다른 상품 {TOP_K}개가 아님")
        unknown = [item for item in items if item not in catalog_ids]
        if unknown:
            raise ValueError(f"{row[0]}: 카탈로그에 없는 상품 ID {unknown}")
```

- [ ] **Step 4: Run, expect PASS** — 5 passed.

- [ ] **Step 5: Commit** — `feat: add submission writer and validator` (files: `src/submission.py tests/test_submission.py`).

---

### Task 6: dev split (`src/splits.py` + `scripts/make_dev_split.py`)

**Files:**
- Create: `src/splits.py`, `scripts/make_dev_split.py`, `splits/dev_query_ids.txt` (generated)
- Test: `tests/test_splits.py`

- [ ] **Step 1: Write failing tests**

```python
from src.splits import load_dev_query_ids, make_dev_split, save_dev_query_ids

IDS = [f"TR{i:05d}" for i in range(100)]


def test_dev_split_size_and_subset():
    dev = make_dev_split(IDS, n_dev=10, seed=42)
    assert len(dev) == 10
    assert len(set(dev)) == 10
    assert set(dev) <= set(IDS)


def test_dev_split_independent_of_input_order():
    assert make_dev_split(IDS, n_dev=10, seed=42) == make_dev_split(IDS[::-1], n_dev=10, seed=42)


def test_dev_split_is_sorted():
    dev = make_dev_split(IDS, n_dev=10, seed=42)
    assert dev == sorted(dev)


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "dev.txt"
    save_dev_query_ids(["TR00003", "TR00001"], path)
    assert load_dev_query_ids(path) == ["TR00003", "TR00001"]
```

- [ ] **Step 2: Run, expect FAIL** — `No module named 'src.splits'`.

- [ ] **Step 3: Implement `src/splits.py`**

```python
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
```

- [ ] **Step 4: Run, expect PASS** — 4 passed.

- [ ] **Step 5: Implement `scripts/make_dev_split.py`**

```python
"""train_gold.json에서 dev split 2,000건을 뽑아 splits/dev_query_ids.txt로 저장.

실행: python -m scripts.make_dev_split
"""
from src.data import load_train
from src.splits import DEV_SPLIT_PATH, make_dev_split, save_dev_query_ids


def main() -> None:
    train_ids = [q["query_id"] for q in load_train()]
    dev_ids = make_dev_split(train_ids)
    save_dev_query_ids(dev_ids)
    print(f"dev {len(dev_ids):,}건 / train 전체 {len(train_ids):,}건 → {DEV_SPLIT_PATH}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Generate on real data twice, confirm identical**

```bash
PYTHONUTF8=1 $PY -m scripts.make_dev_split && md5sum splits/dev_query_ids.txt
PYTHONUTF8=1 $PY -m scripts.make_dev_split && md5sum splits/dev_query_ids.txt
wc -l splits/dev_query_ids.txt
```
Expected: prints `dev 2,000건 / train 전체 20,000건`; both md5 identical; 2000 lines.

- [ ] **Step 7: Commit** — `feat: add fixed dev split for local evaluation` (files: `src/splits.py scripts/make_dev_split.py tests/test_splits.py splits/dev_query_ids.txt`).

---

### Task 7: Random baseline + `run_all.sh`

**Files:**
- Create: `scripts/dummy_baseline.py`, `run_all.sh`
- Test: `tests/test_dummy_baseline.py`

- [ ] **Step 1: Write failing tests**

```python
import random

from scripts.dummy_baseline import random_predictions

CATALOG = [f"I{i:05d}" for i in range(100)]


def test_random_predictions_shape():
    preds = random_predictions(["q1", "q2"], CATALOG, k=10, rng=random.Random(42))
    assert list(preds) == ["q1", "q2"]
    for items in preds.values():
        assert len(items) == 10
        assert len(set(items)) == 10
        assert set(items) <= set(CATALOG)


def test_random_predictions_deterministic():
    a = random_predictions(["q1"], CATALOG, k=10, rng=random.Random(42))
    b = random_predictions(["q1"], CATALOG, k=10, rng=random.Random(42))
    assert a == b
```

- [ ] **Step 2: Run, expect FAIL** — `No module named 'scripts.dummy_baseline'`.

- [ ] **Step 3: Implement `scripts/dummy_baseline.py`**

```python
"""랜덤 베이스라인: 데이터 → 예측 → 제출 파일 → 형식 검사 흐름 확인용.

공식 dummy_baseline.ipynb와 같은 방식(시드 42, query마다 rng.sample)으로 테스트 예측을 만든다.
실행: python -m scripts.dummy_baseline
"""
import random

from src.data import load_catalog, load_test, load_train
from src.evaluate import recall_at_k
from src.splits import load_dev_query_ids
from src.submission import validate_submission, write_submission
from src.utils import OUTPUT_DIR, SEED, STUDENT_ID, TOP_K, set_seed


def random_predictions(query_ids: list[str], catalog_ids: list[str], k: int,
                       rng: random.Random) -> dict[str, list[str]]:
    """각 query마다 카탈로그에서 서로 다른 상품 k개를 무작위로 뽑는다."""
    return {qid: rng.sample(catalog_ids, k) for qid in query_ids}


def main() -> None:
    set_seed(SEED)
    catalog_ids = [item["item_id"] for item in load_catalog()]
    test_ids = [q["query_id"] for q in load_test()]

    # 1) 테스트 예측 → 제출 파일 작성 → 형식 검사
    test_preds = random_predictions(test_ids, catalog_ids, TOP_K, random.Random(SEED))
    path = OUTPUT_DIR / f"{STUDENT_ID}_final.csv"
    write_submission(test_preds, test_ids, path)
    validate_submission(path, test_ids, set(catalog_ids))
    print(f"제출 파일 저장 및 형식 검사 통과: {path} ({len(test_ids):,}행)")

    # 2) dev split으로 로컬 Recall@10 채점 (랜덤이면 약 0.0002가 정상)
    dev_ids = set(load_dev_query_ids())
    gold = {q["query_id"]: q["item_id"] for q in load_train() if q["query_id"] in dev_ids}
    dev_preds = random_predictions(sorted(gold), catalog_ids, TOP_K, random.Random(SEED))
    print(f"dev Recall@{TOP_K}: {recall_at_k(dev_preds, gold):.4f} ({len(gold):,}건)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests, expect PASS** — 2 passed.

- [ ] **Step 5: Write `run_all.sh`**

```bash
#!/usr/bin/env bash
# 최종 Kaggle 제출 파일(outputs/2022100114_final.csv)을 처음부터 재현한다.
# 현재 단계: 랜덤 베이스라인 (최종 방법이 정해지면 아래 단계를 교체)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1

python -m scripts.dummy_baseline
```

- [ ] **Step 6: Run end-to-end**

```bash
PATH=/c/Users/inbo2/anaconda3/envs/bda-final:$PATH bash run_all.sh
```
Expected: `제출 파일 저장 및 형식 검사 통과: ... (19,858행)` and `dev Recall@10: 0.00xx (2,000건)` with value in [0, 0.002].

- [ ] **Step 7: Commit** — `feat: add random baseline and run_all.sh pipeline entry` (files: `scripts/dummy_baseline.py tests/test_dummy_baseline.py run_all.sh`).

---

### Task 8: README + GPU launcher notebook

**Files:**
- Create: `README.md`, `notebooks/launcher.ipynb`

- [ ] **Step 1: Write `README.md`**

````markdown
# DATA304 Final Project — Which Product Are These Reviews About?

Given five reviews of the same product, retrieve the top-10 most likely products from a 50,000-item catalog. Evaluation metric: Recall@10.

## 1. Environment

```bash
conda create -n bda-final python=3.11 -y
conda activate bda-final
pip install -r requirements.txt
```

## 2. Data

Place the provided files in `project_release/` at the repository root:

```
project_release/
├── catalog.json
├── train_gold.json
├── test_queries.json
└── category_taxonomy.txt
```

To use another location, set `DATA_DIR=/path/to/project_release`.

## 3. Reproduce the submission

```bash
bash run_all.sh
```

Output: `outputs/2022100114_final.csv`. The script validates the submission format (row count, order, 10 distinct catalog item IDs per row) before finishing.

> Current status: the pipeline runs a random baseline to verify the end-to-end flow. It will be replaced by the final method.

## 4. Repository layout

| Path | Purpose |
|---|---|
| `src/` | Shared modules: data loading/cleaning, seeding, Recall@k, submission I/O, dev split |
| `scripts/` | Entry points, run as `python -m scripts.<name>` from the repo root |
| `splits/dev_query_ids.txt` | 2,000 training queries held out for local evaluation (seed 42) |
| `notebooks/launcher.ipynb` | Runs this repository on Colab / SageMaker GPUs |
| `tests/` | Unit tests (`python -m pytest`) |

## 5. Reproducibility

All randomness is seeded with 42 (`random`, `numpy`, `torch`, `torch.cuda`) via `src.utils.set_seed`.

## 6. LLM usage

The current pipeline makes no LLM API calls. Review text is never sent to any LLM.
````

- [ ] **Step 2: Write `notebooks/launcher.ipynb`**

Write this JSON verbatim (nbformat 4):

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# GPU 서버 실행기 (Colab / SageMaker)\n",
    "\n",
    "⚠️ **SageMaker는 켜져 있는 동안 38시간 예산이 계속 차감됩니다. 작업이 끝나면 반드시 인스턴스를 Stop하세요.**\n",
    "\n",
    "순서: ① 환경 감지·데이터 경로 → ② 저장소 clone/pull → ③ 패키지 설치 → ④ 실행"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# ① 환경 감지 + 데이터 경로 설정\n",
    "import importlib.util\n",
    "import os\n",
    "from pathlib import Path\n",
    "\n",
    "IN_COLAB = importlib.util.find_spec(\"google.colab\") is not None\n",
    "GITHUB_USER = \"ITbo-com\"\n",
    "REPO_NAME = \"20262R0136DATA30400\"\n",
    "\n",
    "if IN_COLAB:\n",
    "    from google.colab import drive\n",
    "    drive.mount(\"/content/drive\")\n",
    "    WORK_DIR = Path(\"/content\")\n",
    "    DATA_DIR = Path(\"/content/drive/MyDrive/bda_final/project_release\")  # Drive에 올린 위치에 맞게 수정\n",
    "else:\n",
    "    # SageMaker notebook instance는 /home/ec2-user/SageMaker만 재시작 후에도 유지됨\n",
    "    sm_dir = Path(\"/home/ec2-user/SageMaker\")\n",
    "    WORK_DIR = sm_dir if sm_dir.exists() else Path.home()\n",
    "    DATA_DIR = WORK_DIR / \"project_release\"  # 업로드한 위치에 맞게 수정\n",
    "\n",
    "os.environ[\"DATA_DIR\"] = str(DATA_DIR)\n",
    "print(\"Colab\" if IN_COLAB else \"SageMaker\", \"| DATA_DIR =\", DATA_DIR)\n",
    "assert (DATA_DIR / \"catalog.json\").exists(), \"데이터 폴더를 찾을 수 없습니다\""
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# ② private 저장소 clone 또는 pull (토큰은 노트북·디스크에 남기지 않음)\n",
    "import subprocess\n",
    "from getpass import getpass\n",
    "\n",
    "token = None\n",
    "if IN_COLAB:\n",
    "    try:\n",
    "        from google.colab import userdata\n",
    "        token = userdata.get(\"GITHUB_TOKEN\")  # Colab 왼쪽 열쇠 아이콘(Secrets)에 등록\n",
    "    except Exception:\n",
    "        pass\n",
    "token = token or os.environ.get(\"GITHUB_TOKEN\") or getpass(\"GitHub token: \")\n",
    "\n",
    "REPO_DIR = WORK_DIR / REPO_NAME\n",
    "auth_url = f\"https://{token}@github.com/{GITHUB_USER}/{REPO_NAME}.git\"\n",
    "\n",
    "def git(*args):\n",
    "    r = subprocess.run([\"git\", *args], capture_output=True, text=True)\n",
    "    print((r.stdout + r.stderr).replace(token, \"***\"))\n",
    "    r.check_returncode()\n",
    "\n",
    "if REPO_DIR.exists():\n",
    "    git(\"-C\", str(REPO_DIR), \"pull\", auth_url, \"main\")\n",
    "else:\n",
    "    git(\"clone\", auth_url, str(REPO_DIR))\n",
    "    # 토큰이 .git/config에 남지 않도록 remote 주소를 토큰 없는 주소로 교체\n",
    "    git(\"-C\", str(REPO_DIR), \"remote\", \"set-url\", \"origin\", f\"https://github.com/{GITHUB_USER}/{REPO_NAME}.git\")\n",
    "os.chdir(REPO_DIR)\n",
    "git(\"log\", \"--oneline\", \"-3\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# ③ 패키지 설치: GPU 서버에 이미 CUDA용 torch가 있으면 다시 설치하지 않음 (다운로드 수 GB 절약)\n",
    "if importlib.util.find_spec(\"torch\") is not None:\n",
    "    reqs = [l for l in Path(\"requirements.txt\").read_text().splitlines() if not l.lower().startswith(\"torch==\")]\n",
    "    Path(\"/tmp/requirements_no_torch.txt\").write_text(\"\\n\".join(reqs) + \"\\n\")\n",
    "    %pip install -q -r /tmp/requirements_no_torch.txt\n",
    "else:\n",
    "    %pip install -q -r requirements.txt\n",
    "\n",
    "import torch\n",
    "print(\"torch\", torch.__version__, \"| CUDA:\", torch.cuda.is_available(),\n",
    "      torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# ④ 실행: 전체 재현 파이프라인 (개별 스크립트는 예: !python -m scripts.dummy_baseline)\n",
    "!bash run_all.sh"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "✅ 결과물은 `outputs/`에 저장됩니다. 필요한 파일을 내려받은 뒤 **SageMaker 인스턴스를 Stop**하세요."
   ]
  }
 ],
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python"}
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
```

- [ ] **Step 3: Verify notebook is valid JSON with 6 cells**

Run: `PYTHONUTF8=1 $PY -c "import json; nb=json.load(open('notebooks/launcher.ipynb', encoding='utf-8')); print(nb['nbformat'], len(nb['cells']))"`
Expected: `4 6`.

- [ ] **Step 4: Commit** — `docs: add README and GPU launcher notebook` (files: `README.md notebooks/launcher.ipynb`).

---

### Task 9: Full verification + GitHub private repo

- [ ] **Step 1: Full test suite** — `PYTHONUTF8=1 $PY -m pytest -v` → 28 passed (3+8+6+5+4+2).

- [ ] **Step 2: Clean-state rerun** — `rm -rf outputs && PATH=/c/Users/inbo2/anaconda3/envs/bda-final:$PATH bash run_all.sh` → same output as Task 7 Step 6.

- [ ] **Step 3: Confirm nothing sensitive is tracked** — `git ls-files` must not list `project_release/`, PDFs, `final_project_ko.md`, or `outputs/`.

- [ ] **Step 4: Create private repo and push**

```bash
gh repo create 20262R0136DATA30400 --private --source=. --remote=origin --push
gh repo view ITbo-com/20262R0136DATA30400 --json visibility,url
```
Expected: `"visibility":"PRIVATE"`.

- [ ] **Step 5: Check commit email linkage** — `gh api user/emails --jq '.[].email'`; confirm `inbo2002@naver.com` is listed. If the scope is missing or the email is absent, tell the user to add it at GitHub → Settings → Emails (otherwise commits won't count as theirs).
