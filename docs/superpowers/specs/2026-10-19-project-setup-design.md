# 기말 프로젝트 기본 세팅 설계

- 작성일: 2026-10-19
- 범위: 기말 프로젝트(리뷰 5개 → 카탈로그 상품 top-10 검색)의 **기본 시작 세팅**. BM25 / dense retrieval / learning-to-rank 같은 실제 방법 구현은 이 문서의 범위가 아니며, 각각 별도 설계로 진행한다.

## 1. 목표

1. 로컬, Colab, SageMaker 어디서 실행해도 **같은 코드가 같은 결과**를 내는 저장소 구조를 만든다.
2. 이후 모든 실험이 함께 쓸 공통 부품(데이터 로딩, 리뷰 정리, 시드 고정, Recall@10 채점, 제출 CSV 작성 및 검사)을 만든다.
3. 랜덤 더미 베이스라인으로 "데이터 → 예측 → 제출 파일 → 형식 검사" 전체 흐름이 끝까지 도는 것을 확인한다.
4. GitHub private 저장소 `20262R0136DATA30400`에 올린다.

## 2. 확정된 전제

| 항목 | 내용 |
|---|---|
| 학번 / 제출 파일 | `2022100114` / `2022100114_final.csv` |
| 연산 환경 | 로컬(MX450 2GB, 개발용), Colab, 학교 AWS SageMaker/Jupyter(24GB VRAM, **총 38시간**) |
| 데이터 위치 | `project_release/` (공식 배포 폴더 이름 그대로, git 제외) |
| 리뷰 텍스트 정책 | 예측 파이프라인에서 리뷰 텍스트(요약·재작성 포함)를 **어떤 LLM에도 보내지 않는다**. 코딩 도우미가 개발 중 리뷰를 보는 것은 허용됨(사용자 확인, 2026-10-19). |
| 시드 | Python / NumPy / PyTorch 모두 42로 고정 |
| 콘솔 인코딩 | Windows 콘솔이 cp949라 Python을 UTF-8 모드로 실행(`PYTHONUTF8=1`) |

## 3. 데이터 파악 요약

- `catalog.json`: 상품 50,000개 (`item_id`, `title`, `store`, `features`, `description`). title은 비어 있는 상품이 없고, description은 39.7%가 비어 있다. store 종류는 23,550개다.
- `train_gold.json`: 20,000건. 정답 상품 2만 개가 **모두 서로 다르다**. 카테고리 500개가 모두 등장하며, 카테고리당 평균 40건, 최대 190건이다. 리뷰 필드는 `text`, `rating`, `helpful_vote`, `verified_purchase`, `timestamp`다.
- `test_queries.json`: 19,858건이고 모두 리뷰 5개씩이다. 리뷰 길이와 별점 분포는 train과 거의 같다.
- 리뷰 잡음: `<br />` 등 HTML 태그(약 1.9만 개 리뷰), `[[VIDEOID:...]]` 마커(약 1,800개 리뷰).
- 가설(이번 범위에서는 검증하지 않음): 테스트 정답은 train 정답 2만 개와 겹치지 않고, 나머지 3만 개 안에 있을 수 있다. 이후 Kaggle 제출로 검증한다.

## 4. 접근 방식

**스크립트 중심 + 얇은 런처 노트북**을 택한다. 로직은 모두 `src/`와 `scripts/`의 `.py`에 두고, 노트북은 GPU 서버에서 저장소를 받아 설치하고 스크립트를 실행하는 역할만 맡는다. 탐색이 필요하면 노트북에서 `src`를 import해서 쓴다.

검토했다가 택하지 않은 안:
- **노트북 중심:** 실행 순서가 꼬이면 재현이 깨지고, 세 방법 사이에 코드가 중복된다.
- **혼합:** 노트북이 늘어날수록 노트북 중심과 같은 문제가 생긴다.

## 5. 저장소 구조

저장소 루트는 현재 `final_project/` 폴더다.

```
final_project/
├─ CLAUDE.md                 # 프로젝트 규칙 (영어, 간결)
├─ README.md                 # 조교용 재현 방법 (영어)
├─ requirements.txt
├─ run_all.sh                # 최종 결과 재현 진입점 (현재: 더미 베이스라인)
├─ .gitignore
├─ src/
│  ├─ __init__.py
│  ├─ utils.py
│  ├─ data.py
│  ├─ evaluate.py
│  ├─ splits.py
│  └─ submission.py
├─ scripts/
│  ├─ __init__.py
│  ├─ make_dev_split.py
│  └─ dummy_baseline.py
├─ splits/dev_query_ids.txt  # dev split 목록 (git 포함)
├─ notebooks/launcher.ipynb
├─ tests/
├─ docs/superpowers/specs/
├─ project_release/          # 데이터 (git 제외)
└─ outputs/                  # 결과물 (git 제외)
```

- 실행 규칙: 항상 저장소 루트에서 `python -m scripts.<이름>` 형태로 실행한다. 이렇게 하면 `src` import 경로가 어느 환경에서나 같다.
- `.gitignore` 대상: `project_release/`, `outputs/`, `final_project*.pdf`, `final_project_ko.md`, `__pycache__/`, `.ipynb_checkpoints/`, `.pytest_cache/`, 모델 가중치(`*.pt`, `*.bin`, `*.safetensors`), `.env`

## 6. 모듈 설계

### `src/utils.py`
- `PROJECT_ROOT`: 저장소 루트 경로
- `get_data_dir()`: 환경변수 `DATA_DIR`가 있으면 그 경로를, 없으면 `PROJECT_ROOT/project_release`를 쓴다. Colab/SageMaker에서는 `DATA_DIR`로 위치를 바꾼다.
- `OUTPUT_DIR = PROJECT_ROOT/outputs`
- `STUDENT_ID = "2022100114"`
- `set_seed(seed=42)`: `random`, `numpy`, `torch`, `torch.cuda` 시드를 모두 고정한다.

### `src/data.py`
- `load_catalog`, `load_train`, `load_test`: JSON을 읽어 `list[dict]`로 돌려준다(UTF-8). 인자 `data_dir`를 생략하면 `get_data_dir()`를 쓴다.
- `load_taxonomy`: 카테고리 경로 문자열 500개를 리스트로 돌려준다.
- `clean_text(s)`: 다음 순서로 정리한다.
  1. `<br />` 등 태그를 공백으로 바꿈
  2. `[[VIDEOID:...]]` 제거
  3. HTML 엔티티 복원
  4. 연속 공백을 하나로 합침
  5. 앞뒤 공백 제거

  태그 제거를 엔티티 복원보다 먼저 해야 한다. 순서가 반대면 `x &lt; y &gt; z`가 `x < y > z`로 바뀐 뒤 `< y >`가 태그로 오인돼 지워진다. 대소문자 변환이나 불용어 제거처럼 방법마다 달라질 처리는 여기서 하지 않는다.

### `src/evaluate.py`
- `recall_at_k(predictions, gold, k=10) -> float`
  - `predictions`는 `{query_id: [item_id, ...]}`, `gold`는 `{query_id: item_id}` 형태다.
  - `gold`의 모든 query에 대해 상위 k개 안에 정답이 있는 비율을 계산한다.
  - 예측이 빠진 query가 있으면 오류를 낸다. 조용히 0점 처리해서 실수를 숨기지 않기 위해서다.

### `src/submission.py`
- `write_submission(predictions, query_ids, path)`: 헤더는 `query_id,item_id_1,...,item_id_10`이고, 행 순서는 `query_ids` 순서를 따른다.
- `validate_submission(path, query_ids, catalog_ids)`: 더미 노트북의 검사 항목을 그대로 옮긴다.
  - 헤더가 일치하는지
  - 행 수와 순서가 일치하는지
  - 행마다 서로 다른 상품 10개인지
  - 모든 상품 ID가 카탈로그에 있는지

  하나라도 어긋나면 오류를 낸다.

### `src/splits.py` + `scripts/make_dev_split.py`
- 뽑기, 저장, 불러오기 로직(`make_dev_split`, `save_dev_query_ids`, `load_dev_query_ids`)은 `src/splits.py`에 둔다. 다른 스크립트도 이 로직을 import해서 쓴다. `scripts/make_dev_split.py`는 이를 실행하기만 하는 얇은 진입점이다.
- train 20,000건 중 2,000건을 `random.Random(42)`로 뽑아 `splits/dev_query_ids.txt`에 저장한다(한 줄에 query_id 하나). 정렬된 ID 목록에서 뽑으므로 입력 순서와 상관없이 결과가 같다.
- 이 파일은 git에 올려 고정하고, 다시 실행해도 같은 목록이 나와야 한다.
- dev 2,000건은 이후 모든 방법의 로컬 평가에 쓰고, 학습에는 나머지 18,000건만 쓴다.

### `scripts/dummy_baseline.py`
- 카탈로그 50,000개 중 서로 다른 10개를 시드 42로 무작위로 뽑는다.
- 테스트 19,858건 예측은 `outputs/2022100114_final.csv`에 저장하고 `validate_submission`으로 검사한다.
- dev 2,000건에도 같은 방식으로 예측해 Recall@10을 출력한다. 기대값은 약 0.0002이고, 0 ~ 0.002 범위면 정상이다.

### `run_all.sh`
- `set -euo pipefail`, `export PYTHONUTF8=1`을 설정한 뒤 단계 스크립트를 순서대로 실행한다. 지금은 `python -m scripts.dummy_baseline` 하나뿐이고, 최종 방법이 정해지면 이 파일만 바꾼다.

## 7. 환경

- 로컬: conda 환경 `bda-final`, Python 3.11.
- `requirements.txt`: numpy, pandas, torch, tqdm, pyyaml, pytest. 설치 후 실제 버전으로 고정한다.
- torch는 플랫폼마다 빌드(CPU/CUDA)가 다르다. 로컬은 CPU wheel로 설치하고, GPU 서버는 PyPI 기본(CUDA) 빌드를 쓴다.
- BM25, transformers, sentence-transformers 등은 해당 방법을 구현할 때 추가한다.

## 8. GPU 서버 흐름: `notebooks/launcher.ipynb`

Colab과 SageMaker에서 같이 쓰는 노트북이다. 셀 순서는 다음과 같다.

1. **경고 셀:** SageMaker는 켜져 있는 동안 38시간 예산이 계속 차감되므로, 작업이 끝나면 반드시 인스턴스를 Stop하라고 안내한다.
2. **환경 감지:** `google.colab`을 import할 수 있으면 Colab으로 보고 Google Drive를 마운트한다. 아니면 SageMaker로 본다.
3. **데이터 경로 설정:** `DATA_DIR` 환경변수를 지정한다. Colab은 Drive 안의 `project_release`, SageMaker는 업로드한 폴더를 가리킨다.
4. **저장소 clone 또는 pull:** private 저장소라서 GitHub fine-grained token을 쓴다. 토큰은 `getpass`로 입력받거나 Colab Secrets에서 읽고, 노트북 안에는 저장하지 않는다.
5. **설치:** `pip install -r requirements.txt`
6. **실행:** `bash run_all.sh` 또는 특정 스크립트를 실행한다.

## 9. 테스트와 완료 기준

### 테스트
- `tests/`는 pytest로 돌린다. 데이터는 진짜 파일이 아니라 `tmp_path`에 만든 작은 가짜 데이터를 쓴다.
- `clean_text`: 태그, 엔티티, VIDEOID, 공백 처리 사례를 확인한다.
- `recall_at_k`: 정답을 그대로 넣으면 1.0, 전부 틀리면 0.0, 일부만 맞으면 그 비율이 나오는지 확인한다. k보다 뒤에 있는 정답은 맞힌 것으로 세지 않는지, 예측이 빠지면 오류를 내는지도 확인한다.
- `write_submission`/`validate_submission`: 정상 파일은 통과해야 한다. 순서가 바뀐 경우, 중복 상품이 있는 경우, 카탈로그에 없는 ID가 있는 경우는 각각 오류가 나야 한다.

### 완료 기준
1. `pytest`가 모두 통과한다.
2. `bash run_all.sh`를 실행하면 `outputs/2022100114_final.csv`가 생성되고 형식 검사를 통과한다.
3. dev Recall@10(랜덤)이 0 ~ 0.002 범위에 있다.
4. `splits/dev_query_ids.txt`를 두 번 만들어도 내용이 같다.
5. GitHub private 저장소 `20262R0136DATA30400`에 push가 끝나 있다.

## 10. 커밋과 GitHub

- 커밋 메시지는 `{type}: description` 형식을 따른다(예: `feat: add Recall@k evaluator`). 의미 단위로 나눠 커밋해서 자연스럽게 커밋 기록을 쌓는다.
- 커밋마다 Co-Authored-By 트레일러를 붙일지 사용자에게 확인한다.
- 확인할 것: 로컬 git 이메일(`inbo2002@naver.com`)이 GitHub 계정 `ITbo-com`에 연결돼 있어야 커밋이 본인 기록으로 잡힌다.
