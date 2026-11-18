# 문제지 안내서 — 직접 채워 보는 리뷰→상품 검색 파이프라인

이 브랜치(`main`)는 모범답안(`solution` 브랜치)과 **파일 구조가 같은 빈칸 문제지**다.

- `src/`의 핵심 함수 몸통이 `raise NotImplementedError("TODO: ...")`로 비어 있다(32개). docstring의 **할 일 / 힌트 / 확인**을 보고 채운다.
- 실행 뼈대(`scripts/`, `src/pipeline.py`, `src/runs.py`, `src/training.py`, `src/config.py`)와 `configs/solution.yaml`, `run_all.sh`, `tests/`는 완성되어 있다. 함수를 채우면 바로 돌아간다.
- 막히면 옆 폴더 `../final_project_solution/`(solution 브랜치)의 같은 파일을 연다. 해설은 그 폴더의 `docs/solution/GUIDE.md`에 있다.
- 세팅만 끝난 원본은 tag `base`로 남아 있다(`git show base`, `git diff base`).

## 0. 준비

```bash
conda activate bda-final
pip install -r requirements.txt
export PYTHONUTF8=1
python -m pytest -q
```

처음에는 **50 failed, 41 passed**가 정상이다. 실패는 모두 빈칸 함수의 `NotImplementedError` 때문이다.

- `tests/test_pipeline.py`는 내부에서 `pool_mask`를 쓰므로 `src/pools.py`를 채우면 함께 통과한다.
- `tests/test_merge.py`의 `seen_share` 테스트는 `fixed_merge`를 쓰므로 그것을 채우면 함께 통과한다.
- 하나씩 채울 때는 해당 파일만 돌린다(예: `python -m pytest tests/test_text.py -q`).

`configs/solution.yaml`의 기본값은 SageMaker L4 24GB에서 최고 점수를 낸 설정이다. Colab T4(16GB)에서 메모리가 부족하면 파일 맨 위 안내대로 배치를 낮춘다.

## 1. 추천 순서

각 단계는 **(1) 테스트 통과 → (2) 스크립트 실행 → (3) dev 점수 확인** 순서로 진행한다. 점수는 모범답안 실측값이다.

| 순서 | 채울 함수 | 테스트 | 실행 | 정상 dev Recall@10 |
|---|---|---|---|---|
| 1 | `src/text.py`: `item_text`, `select_reviews`, `query_text` | `tests/test_text.py` | — | — |
| 2 | `src/pools.py`: `pool_mask`, `masked_topk` | `tests/test_pools.py` | — | — |
| 3 | `src/bm25.py`: `tokenize`, `BM25.fit`, `BM25._build_weights`, `BM25.score`, `topk_search` | `tests/test_bm25.py` | `python -m scripts.stage_bm25` | 0.6045 (풀 미적용 0.5115) |
| 4 | **Kaggle 제출 1**: `outputs/submissions/bm25.csv`, `bm25_fullpool.csv` | | | 모범답안: 0.31 / 0.51 → §2 |
| 5 | `src/category.py`: `CategoryClassifier.predict_proba`, `top_level_matrix`, `category_features` | `tests/test_category.py` | `python -m scripts.stage_category` | 정확도: 리뷰 0.63, 상품 0.78 |
| 6 | `src/candidates.py`: `rrf_fuse` | `tests/test_candidates.py` | — | — |
| 7 | `src/features.py`: `run_features`, `text_features` / `src/ltr.py`: `fit_ranker`, `cross_val_scores` | `tests/test_features.py`, `tests/test_ltr.py` | 아래 "GPU 없이 LTR" | 0.6275 (dual-softmax까지 0.6445) |
| 8 | `src/dense.py`: `mean_pool`, `encode`, `search` | `tests/test_dense.py` | (GPU) `stage_dense_zeroshot` | 0.478 |
| 9 | `src/biencoder_train.py`: `info_nce_loss`, `make_epoch_examples`, `train_biencoder`의 `loss_fn` | `tests/test_biencoder_train.py` | (GPU) `stage_dense_finetune` | 0.6855 |
| 10 | `src/reranker.py`: `listwise_loss`, `make_groups`, `score_candidates` | `tests/test_reranker.py` | (GPU) `stage_candidates` → `stage_reranker` | 후보 0.671 → 재정렬 0.739 |
| 11 | `src/postprocess.py`: `dual_softmax` | `tests/test_postprocess.py` | `stage_ltr` | LTR 0.783 (dual-softmax 0.7815 → 미적용) |
| 12 | `src/merge.py`: `fixed_merge`, `mixture_merge`, `calibrate_offset`, `fit_temperature` | `tests/test_merge.py` | `stage_merge` | dev로 못 잼 → **Kaggle 제출 2** (§2) |

GPU 없이 LTR까지 해 보는 방법(순서 7):

```bash
export OUTPUT_DIR=outputs/cpu_only
mkdir -p $OUTPUT_DIR/cache && cp outputs/cache/bm25_*.npz outputs/cache/category.npz $OUTPUT_DIR/cache/
python -m scripts.stage_candidates --runs bm25
python -m scripts.stage_ltr --runs bm25
unset OUTPUT_DIR
```

## 2. 꼭 알아야 할 함정: test 정답의 약 절반은 train 상품이다

**처음 가정.** train 정답 상품 2만 개가 모두 서로 달라서 "test 정답도 train 정답 밖에 있다"고 보고, test 후보에서 train 상품 2만 개를 뺐다(`pool.exclude_train_items`). dev에서는 BM25가 0.5115 → 0.6045로 올랐다.

**Kaggle 결과(순서 4).** 가정이 틀렸다.

| 제출 | dev | Kaggle | 뜻 |
|---|---|---|---|
| `bm25.csv` (train 상품 제외) | 0.6045 | 0.31 | 0.31 ≈ (1 − p) × 0.60 → **p ≈ 0.49** |
| `bm25_fullpool.csv` (5만 개 전체) | 0.5115 | 0.51 | dev와 같음 |
| 전체 파이프라인, 새 상품 목록만 | 0.783 | 0.38 | 정답의 절반을 처음부터 후보에서 지운 셈 |

**고친 설계.** 그래서 [1]~[6]을 같은 test 질의로 두 번 돌린다(뼈대에 이미 들어 있음).

1. `test`: train 상품을 뺀 3만 개에서 찾는다 → 새 상품 목록 (`submissions/final.csv`)
2. `test_seen`: train 상품 2만 개 안에서만 찾는다 → train 상품 목록 (`submissions/final_seen.csv`). 이미 학습한 모델을 그대로 쓴다.
3. [7] `stage_merge`: 두 목록을 10칸으로 합친다. 세 방식의 파일(`merged_fixed/mixture/offset.csv`)을 모두 만들고, `merge.method`로 고른 것이 최종 파일 `2022100114_final.csv`가 된다.

**Kaggle 제출 2(순서 12).** 모범답안 결과: `final_seen.csv` 0.4314, `merged_fixed` 0.7193, **`merged_mixture` 0.7203**(최종), `merged_offset` 0.7118. 내 구현이 이 근처면 맞게 채운 것이다.

- 단계별 제출 파일(`bm25.csv`, `dense_ft.csv`, `rerank.csv` 등)은 새 상품 목록만이라 Kaggle 점수가 실제의 절반 정도로 나온다. 단계끼리 비교할 때 주의한다.
- 이전 결과 폴더(`OUTPUT_DIR`)가 남아 있으면 `[dense_zs] 결과가 없는 split만 계산: test_seen`처럼 빠진 split만 계산한다. 재학습은 하지 않는다.

## 3. 단계별 공부 포인트

1. **text**: 리뷰 5개를 왜 각각 잘라서 붙이는가? 자르지 않으면 어떤 리뷰가 사라지는가?
2. **pools**: `np.argpartition`과 `np.argsort`의 차이. 5만 개 전부 정렬하지 않고 상위 k개만 고르는 방법.
3. **BM25**: 수식의 각 항(idf, k1, b)이 무엇을 하는지 `tests/test_bm25.py::test_bm25_matches_formula`를 손으로 계산해 본다. `python -m scripts.stage_bm25 --grid`로 k1, b를 바꿔 보며 점수가 어떻게 움직이는지 본다.
4. **category**: 왜 상품 분류기 학습에서 dev 정답 상품을 빼야 하는가(정보 누출)?
5. **RRF**: 점수가 아니라 순위를 쓰는 이유.
6. **LTR**: 왜 train-part가 아니라 dev로 LambdaMART를 학습하는가? GroupKFold를 질의 단위로 나누는 이유는?
7. **dense**: mean pooling에서 padding을 빼야 하는 이유. 길이순 정렬로 빨라지는 이유.
8. **InfoNCE**: 배치 안 다른 상품이 왜 공짜 오답이 되는가? temperature가 작으면 어떻게 되는가?
9. **cross-encoder**: bi-encoder와 무엇이 다르고, 왜 후보 100개에만 쓰는가? listwise와 pointwise의 차이.
10. **dual-softmax**: "한 상품 = 한 문제"라는 데이터 구조를 어떻게 점수에 반영하는가?
11. **dev와 test**: dev 점수(0.783)로는 왜 §2의 문제를 발견할 수 없었는가? (힌트: dev 정답이 trainpart에 있을 수 있는가?)
12. **merge**: 두 목록의 점수를 그대로 비교하면 왜 안 되는가? mixture가 softmax를 목록 *안에서만* 계산하는 이유는?

## 4. 막혔을 때

| 증상 | 확인할 것 |
|---|---|
| `FileNotFoundError: ... 먼저 python -m scripts.X 를 실행하세요` | 앞 단계를 먼저 실행 |
| 결과가 바뀌지 않음 | 이미 캐시가 있으면 단계를 건너뛴다 → `--force` |
| 점수가 0에 가까움 | `masked_topk`가 점수 **내림차순**인지, 후보 풀 mask의 True/False 방향이 맞는지 |
| Kaggle 점수가 dev의 절반쯤 | 새 상품 목록만 낸 것이다 → `2022100114_final.csv`(두 목록을 합친 파일)를 냈는지 확인 |
| 로컬에서 너무 느림 | `--debug`로 작은 부분집합부터 |
| GPU 메모리 부족 (T4) | `configs/solution.yaml` 맨 위 안내대로 배치를 낮춘다 |

정답 코드: `../final_project_solution/src/<같은 파일>` · 해설: `../final_project_solution/docs/solution/GUIDE.md`
