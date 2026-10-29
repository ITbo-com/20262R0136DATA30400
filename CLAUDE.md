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

## Branches
- tag `base`: setup only (random baseline). `main`: practice skeleton — the user fills `NotImplementedError` functions in `src/` themselves (guide: `docs/practice/GUIDE.md`); do not fill them unless asked. `solution` (worktree `../final_project_solution`): complete reference pipeline + `docs/solution/GUIDE.md`.

## Compute
Local MX450 2GB = dev only. GPU: Colab, or school SageMaker 24GB with a 38h total budget (stop when idle). Use `notebooks/launcher.ipynb`.
