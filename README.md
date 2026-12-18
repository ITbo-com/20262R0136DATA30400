# DATA304 Final Project — Which Product Are These Reviews About?

Given five reviews of the same product, retrieve the 10 most likely products from a 50,000-item catalog. Metric: Recall@10.

`bash run_all.sh` rebuilds the final submission from the raw data with no edits (Kaggle public Recall@10: **0.86927**).

## 1. Method

1. **Candidates.** A hybrid search keeps the best 300 products per query; the reranker reads the top 200.
   - BM25 over the product text, with the title repeated three times and query words down-weighted when they are common in reviews ("love", "great").
   - A dense bi-encoder (`sentence-transformers/msmarco-bert-base-dot-v5`) fine-tuned with a listwise softmax loss over in-batch negatives.
   - Min-max normalized scores are mixed: 0.4 × BM25 + 0.6 × dense.
2. **Reranking.** A cross-encoder (`cross-encoder/ms-marco-MiniLM-L6-v2`), fine-tuned with a listwise softmax loss (1 positive, 15 hard negatives from the hybrid top 200), reads each review together with each candidate. The five review scores are averaged and mixed: 0.4 × hybrid + 0.6 × cross-encoder.
3. **Training reviews.** Many test products also appear in the training data with five other reviews. Two scores from those reviews are added to the reranked score, each with weight 0.6:
   - *Review documents:* the training reviews are appended to the text of their products and BM25 is run again. The score is the change in BM25.
   - *Review votes:* the query is compared with the training reviews alone (BM25, no product text). Each query gives one point, shared among the best matches with a softmax.
4. **Review times and review metadata.** The timestamps, helpful votes and star ratings of the reviews show whether a product fits the query, independently of what the text says. Reviews of the same product are similar in these fields: the share of the variance that lies between products (intraclass correlation, training data) is 0.84 for the timestamp, 0.71 for log(1 + helpful votes) and 0.18 for the rating. Verified-purchase flags (0.49) and text lengths (0.38) are not used: with them the public score was the same (0.86927), so the smaller set was kept. The scores are log-likelihood ratios from two logistic regressions:
   - *Products with training reviews:* count how many of the 25 (query review, training review) pairs have the query review first. Ten reviews of one product that were split at random give a mixed order; a count of 0 or 25 (no overlap) has a chance of only 0.8%, but half of the wrong candidates look like that. The first regression combines this count with 7 date features, such as how close the query dates are to the training-review dates (kernel density), and 8 features that measure how much the helpful votes and ratings of the five query reviews and the five training reviews differ. It is trained on 702 test queries whose product is clear from the text alone (the reranker and the review-to-review search agree with a clear lead); no test labels are used. Weight 0.1.
   - *Other products:* ridge regressions predict the typical review date and the mean of the two metadata fields from the product text and store. The second regression uses the differences between these predictions and the query. It is trained on 18,000 training products with their own reviews (predicted out of fold) and on wrong candidates of the held-out queries. Weight 0.15.
5. **Demand correction.** Each product belongs to almost exactly one query, so products that many queries compete for are lowered and products that few queries want are raised. When demand is counted, queries give fewer votes to products whose review times do not fit.
6. **One query per product.** The demand above is counted with BM25 scores only, and after step 5, 37% of the test queries still share their top product with another query. The final scores are turned into match probabilities (a softmax over five features of the score and the rank), and belief propagation between queries and products lowers a product when another query is more likely to own it.

Both pretrained models were trained on MS MARCO only, according to their model cards. No Amazon product data was used.

## 2. Environment

```bash
conda create -n bda-final python=3.11 -y
conda activate bda-final
pip install -r requirements.txt
```

- **GPU:** CUDA with bfloat16 support. Tested only on an NVIDIA L4 (24 GB); smaller GPUs are untested.
- **Disk:** about 4 GB for models and intermediate files.
- **Internet:** the first run downloads the two pretrained models (Hugging Face) and the NLTK stopword list.

## 3. Data

Download the dataset distributed for the course ([Google Drive](https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view?usp=sharing), `project_release.zip`), unzip it and place the provided files in `project_release/` at the repository root:

```
project_release/
├── catalog.json
├── train_gold.json
├── test_queries.json
└── category_taxonomy.txt
```

To use another location, set `DATA_DIR=/path/to/project_release`.

## 4. Reproduce the submission

```bash
bash run_all.sh
```

Output: `outputs/2022100114_final.csv`. The format (row count, order, 10 distinct catalog IDs per row) is validated before the file is written. The full log is in `outputs/logs/run_all.log`.

The run that produced the final submission took 8 hours 42 minutes on an NVIDIA L4:

| Step | Script | Time |
|---|---|---|
| 1. Dense model on 18,000 training queries (provides the reranker's hard negatives) | `dense_train --data trainpart` | 37 min |
| 2. Dense model on all 20,000 training queries (searches the test set) | `dense_train --data full` | 34 min |
| 3. Item and query vectors | `dense_encode` | 6 min |
| 4. BM25 and dense rankings | `make_runs` | 4 min |
| 5. Hybrid candidates | `hybrid --candidates-only` | 1 min |
| 6. Cross-encoder on all 20,000 training queries | `rerank_train --data full` | 226 min |
| 7. Cross-encoder scores for the test candidates | `rerank_predict --model full` | 211 min |
| 8. Training-review scores, review times and metadata, demand correction, one query per product, submission file | `review --votes --time --meta --unique --base rerank --model full` | 2 min * |

\* Measured before the review metadata and the one-query-per-product step were added. Step 8 now takes about 4 minutes on a laptop CPU and needs no GPU. Steps 1–7 have not changed since that run.

- **Resuming.** If the run is interrupted, start the same command again. A training step (1, 2, 6) is skipped when both its record in `outputs/metrics/` and its model folder in `outputs/models/` exist. Delete the record to train again.
- **Trained models.** The three models that produced the final submission are on [Google Drive](https://drive.google.com/file/d/1jTf0vSJtrL-qIgvKZMfcwDsLRDwHmk-O/view?usp=drive_link) (`models_k200.tar`, 964 MB). Run `tar xf models_k200.tar` at the repository root: it restores the three model folders in `outputs/models/` and their records in `outputs/metrics/`, so `run_all.sh` skips steps 1, 2 and 6 and takes about 3 hours 45 minutes on an L4.
- **Quick check.** `bash run_all.sh --debug` runs every step on a tiny subset, also on a CPU (about 40 minutes on a laptop, about 4 GB of free RAM). It writes `outputs/2022100114_final_debug.csv`, which only shows that the code runs; its predictions are meaningless.

## 5. Chosen settings

`run_all.sh` uses recorded settings and does not tune again. Except where the table names the public leaderboard, they were chosen on 2,000 held-out training queries (`splits/dev_query_ids.txt`).

| Setting | Value | Chosen with | Stored in |
|---|---|---|---|
| BM25 | k1 3.0, b 1.0, title × 3, review IDF | `bm25_tune`, `bm25plus_tune`, `hybrid_tune` | `scripts/make_runs.py` |
| Dense model | listwise loss, 384 item tokens, 3 epochs | `dense_grid.sh`, `dense_summary` | `run_all.sh` |
| Hybrid mix | min-max, dense weight 0.6 | `hybrid_tune` | `scripts/hybrid.py` |
| Reranker | one review at a time, weight 0.6, 2 epochs | `rerank_dev.sh`, `rerank_tune` | `configs/rerank_choice.json`, `run_all.sh` |
| Reranker | top 200 products | simulation of the full scoring on the held-out queries | `configs/rerank_choice.json` |
| Demand correction | strength 0.05 | `demand_tune`, simulation of the full scoring | `configs/demand_rerank.json` |
| Review times | score tables, regression coefficients | `time_tune` | `configs/time_signal.json` |
| Review times and metadata | coefficients of the two regressions | `meta_tune` | `configs/meta_signal.json` |
| Review times and metadata | weights 0.1 (products with training reviews) and 0.15 (others) | simulation on the held-out queries; using the metadata for both groups: public leaderboard, best of two | `src/meta_signal.py` |
| Review metadata | helpful votes and rating, without verified purchase and text length | public leaderboard: same score with and without the two fields, so the smaller set was kept | `src/meta_signal.py` |
| Review times | weight 0.3 (demand votes) | simulation on the held-out queries | `src/time_signal.py` |
| One query per product | five softmax weights, 3.5% chance that the product is not among the candidates | simulation of the full scoring on the held-out queries; this variant: public leaderboard, best of three | `configs/match_prob.json` |
| Training reviews | weights 0.6 (documents) and 0.6 (votes) | public leaderboard, best of five combinations | `src/review_doc.py` |

## 6. Results

Kaggle public Recall@10:

| Method | Recall@10 |
|---|---|
| BM25 | 0.50015 |
| Dense retrieval, zero-shot | 0.41182 |
| Learning-to-rank fine-tuning, bi-encoder, pointwise | 0.60126 |
| Learning-to-rank fine-tuning, bi-encoder, listwise | 0.63379 |
| + hybrid with the stronger BM25 | 0.67489 |
| Learning-to-rank fine-tuning, cross-encoder, listwise (reranks the hybrid top 100) | 0.72655 |
| + mixed with the hybrid score | 0.73592 |
| + demand correction | 0.74811 |
| + review documents only (weight 0.8) | 0.76462 |
| + review documents and review votes | 0.77026 |
| + review times of products with training reviews | 0.81851 |
| + predicted review dates of other products | 0.82415 * |
| + review times in the demand votes | 0.82546 |
| + date features for products with training reviews | 0.83623 |
| + reranking the hybrid top 200 instead of the top 100, all models retrained | 0.84187 |
| + one query per product, half strength | 0.84812 |
| + one query per product, without the demand correction | 0.85406 |
| + one query per product | 0.85416 |
| + review metadata of products with training reviews † | 0.86645 |
| + predicted review metadata of other products † | 0.86927 |
| − verified purchase and text length: helpful votes and rating only (final) | **0.86927** |

\* Measured with a slightly different vocabulary for the date prediction (the 200,000 most frequent terms instead of terms found in at least 5 products).

† Measured with four metadata fields: helpful votes, verified purchase, rating and text length.

## 7. Repository layout

| Path | Purpose |
|---|---|
| `run_all.sh` | Rebuilds the final submission |
| `src/` | Shared modules: data loading, BM25, dense and cross-encoder models, training loops, score fusion |
| `scripts/` | Entry points, run as `python -m scripts.<name>` from the repository root |
| `configs/` | Recorded tuning results used by `run_all.sh` |
| `splits/dev_query_ids.txt` | 2,000 training queries held out for local evaluation (seed 42) |
| `notebooks/launcher.ipynb` | Runs this repository on Colab or SageMaker GPUs |
| `tests/` | Unit tests (`python -m pytest`) |

## 8. Reproducibility notes

- All randomness is seeded with 42 (`random`, `numpy`, `torch`, `torch.cuda`) via `src.utils.set_seed`.
- GPU training is not bit-identical between runs. Expect a score close to 0.86927, not an identical file. A second run of the final code retrained the three models (steps 1, 2 and 6): every training loss and the held-out Recall@10 of the step-1 model stayed within 0.001 of the first run (0.6160 vs 0.6170). That run stopped during step 7 when the cloud instance was shut down.
- The review-time and metadata scores assume that the ten reviews of a product were split at random between the training and test sets. Confident matches support this, but the scores would be weaker for data split by date. Helpful votes also grow with the age of a review, so they would help less for newly written reviews.
- The demand correction and the one-query-per-product step look at all test queries together (transductive inference). They use only the provided review text and no test labels.

## 9. LLM usage

The pipeline makes no LLM API calls. Review text is never sent to any LLM.
