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

> Current status: practice skeleton. The pipeline stages (`scripts/stage_*.py`, configured by `configs/solution.yaml`) are wired up, but core functions in `src/` are left as `NotImplementedError` to be implemented. See `docs/practice/GUIDE.md`. `python -m scripts.dummy_baseline` still produces a valid random submission.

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
