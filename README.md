# Tata Play Subscriber Retention & Support Copilot

## Overview

An internal tool for the Head of Subscriber Experience, built on synthetic, fictional data (amounts in INR). It has four connected parts, and each part consumes what the previous one produced:

| Part | What it does | Main outputs |
|---|---|---|
| A | Audits and cleans the raw exports, stores them in SQLite, answers four SQL questions | `data/clean/*.csv`, `data/tataplay.db`, `sql/queries.sql` |
| B | Predicts April-2026 churn without leakage, with a cost-based alert threshold | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C | K-means segments, a Ridge/Lasso next-cycle spend model, a revenue-at-risk priority list | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | LLM client, few-shot ticket classifier, validated extraction, policy RAG assistant, retention-brief writer | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

Code files: `part_a.py`, `features.py` (shared by Part B and the copilot), `part_b.py`, `part_c.py`, `llm_client.py`, `part_d1_client_demo.py`, `part_d2_classify.py`, `part_d3_extract.py`, `rag.py`, `part_d4_rag.py`, `copilot.py`. The supplied files `generate_data.py` and `mock_llm.py` are unmodified. The full console output of each script is saved as text in `outputs/logs/`.

Every language-model call goes through the offline `mock_llm.py`, so no API key or account is needed. **Live mode:** if `LLM_MODE=live` is set, `call_llm` sends the same payload with `requests.post` to `https://openrouter.ai/api/v1/chat/completions` (you can override this with `LLM_URL`). The key is read from the environment variable `LLM_API_KEY`, which should live in a `.env` file. That file is listed in `.gitignore` and is never committed, and no key appears in the code. No live call is needed for grading.

Library versions: pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0, joblib 1.6.0; SQLite 3.25 or newer. Embedding backend: `SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")` by default. Set `EMBEDDING_BACKEND=onnx` to use Chroma's `ONNXMiniLM_L6_V2` instead (same model, no PyTorch needed).

## Reproduce

```bash
1.  python3.11 -m venv .venv                 # Python 3.11 or 3.12
2.  source .venv/bin/activate                # Windows: .venv\Scripts\activate
3.  pip install -r requirements.txt
4.  python generate_data.py                  # last line: generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
5.  python part_a.py
6.  python part_b.py
7.  python part_c.py
8.  python part_d1_client_demo.py
9.  python part_d2_classify.py
10. python part_d3_extract.py
11. python part_d4_rag.py | tee outputs/logs/part_d4.txt   # first run downloads all-MiniLM-L6-v2 once (~90 MB)
12. python copilot.py
```

The scripts must run in this order, because each one reads the files the previous one wrote. Every random step uses a fixed seed (`random_state=42` unless the brief specifies otherwise).

## Part A

### Audit of the raw tables

`subscribers.csv` has shape (2415, 17). `age` is read as text so that blank and impossible values can be counted.

| column | dtype | missing | % |
|---|---|---|---|
| subscriber_id, city, plan_id, auto_renew, closure_request_logged | str | 0 | 0.00 |
| tenure_months, add_on_count, monthly_recharge_inr, channels_watched, support_calls_90d, churned | int64 | 0 | 0.00 |
| hours_watched_per_week, hd_hours_per_week, sports_hours_per_week | float64 | 0 | 0.00 |
| age | str | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |

`recharges.csv` has shape (13055, 6). All six columns (recharge_id, subscriber_id, recharge_date, amount_inr, status, channel) are read as str and have 0 missing values.

| Audit figure | Value |
|---|---|
| subscribers rows / exact duplicate rows / distinct subscriber_id | 2,415 / 15 / 2,400 |
| blank age / age outside 10–100 / blank payment_mode | 99 / 6 / 116 |
| distinct raw city spellings / auto_renew spellings | 22 / 6 |
| blank next_cycle_recharge_inr | 516 |
| recharges rows / exact duplicates / distinct recharge_id | 13,055 / 60 / 12,995 |
| amount_inr values that are not plain numbers | 366 |
| distinct raw status spellings | 6 (success, SUCCESS, Success, failed, FAILED, pending) |
| recharge rows whose subscriber_id does not exist | 10 |

### Cleaning rules and what they changed

| Table | Rule | Rows / values changed |
|---|---|---|
| subscribers | drop exact duplicate rows | 15 rows removed, 2,400 remain |
| subscribers | city: trim, ignore case, map Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad | 892 values |
| subscribers | auto_renew → Yes / No (Y, yes → Yes; N, no → No) | 695 values |
| subscribers | age outside 10–100 → missing | 6 values |
| recharges | drop exact duplicate rows | 60 rows removed |
| recharges | drop rows whose subscriber does not exist | 10 rows removed, 12,985 remain |
| recharges | lower-case status | 5,099 values |
| recharges | non-numeric amount_inr (e.g. `INR 498`) rebuilt as that subscriber's monthly_recharge_inr | 364 values |
| recharges | recharge_date parsed as a date | all rows |
| plans | copied unchanged | – |

Results after cleaning:
- City counts: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156.
- auto_renew: No 1,355 / Yes 1,045.
- Remaining missing values: 104 age, 114 payment_mode.
- Churned subscribers: 514 (21.42%).
- Recharge status: success 11,442, failed 1,422, pending 121.
- Total successful recharge amount: INR 6,457,573.

**No missing value was filled in Part A.** Imputation belongs inside the Part B pipeline, after the split, so that it is learned from training rows only. Filling values here would let test rows influence the fill values (leakage) and would hide which values were genuinely unknown. Cleaned rows keep their original file order, which is what the Part B split reference assumes.

### SQL (sql/queries.sql, run from part_a.py on data/tataplay.db)

**Q1 — revenue by plan** (successful recharges, INNER JOIN of recharges, subscribers and plans)

| plan_name | revenue (SUM) | AVG | distinct subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas groupby gives the same Premium row: 1,471,199 / 860.35 / 339.

**Q2 — never successfully recharged:** 76 subscribers, of whom 68 have tenure_months = 0. An INNER JOIN keeps only subscribers that have at least one matching successful recharge, so these 76 would simply be missing from the result with no warning. The LEFT JOIN keeps every subscriber and leaves the recharge key NULL where there is no match, which is how they become visible.

**Q3 — ranking within city.** Subscribers with RANK() = 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. ROW_NUMBER() = 1 is exactly 1 per city.

| Kolkata | total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" (one subscriber per city) use ROW_NUMBER() = 1 with a deterministic tie-break. RANK() = 1 and DENSE_RANK() = 1 both return every tied subscriber (10 in Bengaluru), so they give a list, not "the" top spender.

**Q4 — running total for TP00010**

| recharge_id | date | amount | running total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B

### Framing

| Question | Answer |
|---|---|
| Decision the prediction drives | Whether to make a retention offer to a subscriber before April 2026 |
| Who acts, what changes | The retention desk calls or offers deals to flagged subscribers only, instead of nobody or everybody |
| Target column | `churned` (1 = cancelled in April 2026) |
| Type of target | A category (binary classification) |
| Cost of a wrong prediction | Missed churner (false negative): INR 1,200 lost revenue. Needless offer (false positive): INR 300 |

Class balance: 514 of 2,400 subscribers churned (21.42%).

### Modelling table, split, leakage

- **Recharge features** (from clean recharges as of 2026-03-31): `n_success_6m`, `n_failed_6m` and `recency_days`. Counts are 0 when a subscriber has no recharges. recency_days is missing for 76 subscribers.
- **Features:** 12 numeric and 4 categorical (city, plan_id, payment_mode, auto_renew).
- **Split:** 1,440 train / 480 validation / 480 test rows, with 308 / 103 / 103 churners.
- **What each set is for:** the training set fits every imputer, scaler, encoder and model. The validation set compares models and picks the alert threshold. The test set is used once, at the very end, to report the chosen model's performance.

**Leakage.** By the Known when column, `closure_request_logged` is recorded in the label window while the subscriber is leaving, and `next_cycle_recharge_inr` is known only after the next cycle. Neither exists at prediction time, so both are excluded from every model.

| RandomForest (validation) | accuracy | churn F1 |
|---|---|---|
| with the two leaky columns | 0.983 | 0.961 |
| without | 0.823 | 0.514 |

The leaky model mostly reads "a closure request was logged", which only happens once the subscriber is already leaving. In production that column would be empty at scoring time, so the 0.96 F1 would collapse and the desk would receive no early warning at all.

### Preprocessing (fit on training rows only)

- One ColumnTransformer: numeric columns get median imputation then StandardScaler; categorical columns get most-frequent imputation then OneHotEncoder(handle_unknown="ignore").
- 31 output columns. No missing value remains after the transform (checked in code: 0 NaN).
- Learned median age: 38.0.
- Scaler mean of tenure_months: 22.65, versus 22.46 on the full data. They differ because the scaler only sees the 1,440 training rows, which is exactly what keeps validation and test rows from influencing preprocessing.

### Baseline, simple models, overfitting (validation)

| Model | accuracy | precision | recall | churn F1 |
|---|---|---|---|---|
| Majority class ("stays") | 0.785 | – | 0 | 0 |
| LogisticRegression(max_iter=1000) | 0.833 | 0.646 | 0.495 | 0.560 |

| Model | train accuracy | validation F1 |
|---|---|---|
| DecisionTree (unrestricted) | 1.000 | 0.459 |
| RandomForest (100 trees) | 1.000 | 0.514 |

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | **0.545** | 0.488 | 0.489 | 0.468 | 0.440 |

Training accuracy keeps rising with depth while validation F1 peaks at depth 6 and then falls. The widening gap means the deeper trees are memorising noise in the 1,440 training rows rather than learning patterns that generalise. A greedy tree always takes the split that best purifies the current node and has no stopping sense of its own, so without a depth limit it keeps splitting until every leaf is pure.

### Cross-validated tuning (StratifiedKFold 5, shuffle, random_state=42, scoring F1, training rows only)

| Model | grid | combinations | fits | best params | CV F1 (mean ± std) |
|---|---|---|---|---|---|
| LogisticRegression | C ∈ {0.01, 0.1, 1, 10, 100} | 5 | 25 | C=100 | 0.507 ± 0.035 |
| RandomForest | n_estimators {50,100,150} × max_depth {3,4,5,6,8} × max_features {3,4,5} | 45 | 225 | max_depth=8, max_features=5, n_estimators=100 | 0.439 ± 0.061 |

Logistic-regression CV F1 per C: 0.415, 0.500, 0.503, 0.505, 0.507, so every C ≥ 0.1 is within 0.01 of the best. Logistic regression is more consistent across folds (std 0.035 vs 0.061). That matters because a model whose score swings from fold to fold may perform noticeably worse on next month's subscribers than its average suggests.

### Cost-based threshold (validation), then one look at the test set

| Model | cheapest validation threshold | validation cost |
|---|---|---|
| RandomForest | 0.30 | INR 53,100 |
| LogisticRegression | 0.20 | INR 56,400 |

Full validation cost curves are in `outputs/logs/part_b.txt`. The curve is fairly flat between 0.20 and 0.40.

| Test set (480 rows, 103 churners) | TN | FP | FN | TP | precision | recall | F1 | cost |
|---|---|---|---|---|---|---|---|---|
| RandomForest @0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | INR 54,900 |
| LogisticRegression @0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | INR 51,000 |
| No action | – | – | – | – | – | 0 | – | INR 123,600 |
| Offer everybody | – | – | – | – | – | 1 | – | INR 113,100 |

**Selected model: the random forest**, chosen on validation cost (INR 53,100 vs 56,400), not on the test result. On the test set logistic regression happens to be cheaper (51,000 vs 54,900). Choosing it because of that would mean tuning on the test set, so the selection stays as decided on validation. The two models are close in cost, and logistic regression is easier to explain to the retention desk: each coefficient says directly which way a factor pushes risk. The random forest captures interactions such as "many support calls and no auto-renew" that the linear model misses, and its feature importances still give the desk a clear ranked list of drivers. Given the validation evidence, the forest is the pick, with the logistic model kept as the explainable cross-check.

Bars for the selected model on the test set: cost INR 54,900 = 44% of no-action (≤ 60% ✔), recall 0.718 (≥ 0.55 ✔), F1 0.607 (≥ 0.50 ✔).

### Explanation, persistence, scoring

| Random-forest feature | importance | business reading |
|---|---|---|
| support_calls_90d | 0.196 | Frustrated subscribers who keep calling are the most likely to leave |
| recency_days | 0.091 | A long gap since the last successful recharge signals someone already drifting away |
| tenure_months | 0.082 | New subscribers have not built a habit yet |
| n_success_6m | 0.079 | Fewer successful recharges means a weaker payment relationship |
| hd_hours_per_week | 0.067 | Heavy viewers get value from the service and stay |

| Logistic coefficient | sign (value) | business reading |
|---|---|---|
| support_calls_90d | + (1.07) | Each extra support call raises churn risk |
| tenure_months | − (−0.51) | Longer-tenured subscribers are safer |
| n_failed_6m | + (0.21) | Failed recharges push people out, so fixing payments matters |
| recency_days | + (0.27) | The longer since the last success, the riskier |

- The selected pipeline was saved with `joblib.dump` to `outputs/churn_model.joblib`. After reloading it with `joblib.load`, its test probabilities are identical to the originals (checked with an exact equality assert).
- `outputs/test_scores.csv`: 480 rows with subscriber_id, churn_probability, churned.
- **No imputer, scaler, encoder or threshold search saw test rows.** The sets were used in this order:
  1. split off test (20%), then split the rest into train and validation;
  2. on train: fit preprocessing and models, run the grid searches;
  3. on validation: compare models, run the leakage experiment, pick thresholds by cost, select the model;
  4. on test: one evaluation of both tuned models at their fixed thresholds, then write `test_scores.csv`.

## Part C

### K-means on tenure_months, hours_watched_per_week, monthly_recharge_inr (standardised)

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| inertia | 3728.2 | 2813.0 | 2193.9 | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| silhouette | 0.420 | 0.346 | 0.340 | 0.343 | 0.344 | 0.364 | 0.336 |

- **Inertia always falls with K.** More centroids can only bring each point closer to its nearest centre, so K=8 always has lower inertia than K=2. Taken alone, inertia would always pick the largest K.
- **K=2 has the best silhouette** because a coarse new-vs-established split is very clean. But two groups are too blunt to act on, so neither fact alone picks K.
- **Choice: K=4.** The biggest drops in inertia stop around K=4–5 (the elbow), silhouette is flat at about 0.34 from K=3 to K=6, and four segments map onto distinct business actions.

### Profile (K=4; cluster numbers are only labels and have no order)

| segment_id | name | size | mean tenure | mean hours/week | mean monthly recharge | churn rate | recommended action |
|---|---|---|---|---|---|---|---|
| 3 | **At-Risk** Newcomers | 784 | 6.3 | 14.9 | INR 514 | 32.8% | Onboarding call in the first 3 months plus auto-renew setup |
| 0 | Budget Regulars | 593 | 23.6 | 7.1 | INR 301 | 22.4% | Push auto-renew and digital payment; keep price-sensitive offers small |
| 1 | Loyal Mid-tier | 543 | 34.2 | 22.2 | INR 560 | 13.4% | Upsell HD or add-on packs matched to their viewing |
| 2 | **Premium** Bingers | 480 | 34.2 | 33.6 | INR 942 | 10.6% | Protect with priority support and early access to new channels |

The churn label is used only to describe the segments, never to build them.

**New subscriber** (tenure 4, 15 h/week, INR 520):
- Scaled with the fitted scaler: [−1.206, −0.323, −0.143].
- Euclidean distance to each centroid: 0 → 1.708, 1 → 2.094, 2 → 3.117, 3 → **0.153**.
- Nearest centroid by hand: segment 3, At-Risk Newcomers. `kmeans.predict` agrees.

`outputs/segments.csv` holds subscriber_id, segment_id and segment_name for all 2,400 subscribers.

### Collinearity and the spend model

Correlation pairs with |r| > 0.9:
- hours–HD 0.979
- hours–sports 0.947
- hours–channels 0.938
- HD–sports 0.927
- HD–channels 0.921

sports–channels is 0.891, just below the line.

Spend model: non-churned subscribers only, with 1,508 train and 378 test rows. Each pipeline is StandardScaler followed by the model.

| Model | best alpha | CV R² | test R² | MAE | RMSE |
|---|---|---|---|---|---|
| LinearRegression | – | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

**Lasso zero coefficients:** tenure_months, hours_watched_per_week and channels_watched. The remaining coefficients are monthly_recharge 269.6, hd_hours 31.0, sports_hours 23.9 and support_calls −0.9. When features are nearly copies of each other, the L1 penalty finds it cheaper to keep one of them and set the others exactly to zero, because the survivor can carry the shared signal on its own. Total hours is almost the sum of HD and sports viewing, so it is redundant and gets dropped, while tenure simply has no real effect on spend.

**Stability** of the hours_watched_per_week coefficient across five 80% subsamples (population std, ddof=0):

| Model | coefficients | std (ddof=0) | std (ddof=1) |
|---|---|---|---|
| LinearRegression | −5.73, −1.71, −4.84, −7.74, −4.73 | 1.945 | 2.175 |
| Ridge(alpha=30) | 13.26, 15.55, 13.58, 13.02, 13.79 | 0.896 | 1.001 |

With correlated features the plain linear coefficient swings with the sample and even comes out negative, although more viewing obviously means more spend. Individual coefficients therefore cannot be read as "the effect of this feature" here, even though predictions stay excellent. Ridge spreads the weight across the correlated group and is about twice as stable.

### Revenue at risk

revenue_at_risk_inr = churn_probability (Part B random forest) × predicted next recharge (best Ridge pipeline). The top 15 test subscribers are in `outputs/retention_priority.csv`. Together they carry **INR 8,716.53** of revenue at risk, and **12 of the 15 actually churned** (base rate 21%).

| subscriber | p(churn) | predicted next recharge | revenue at risk | segment | churned |
|---|---|---|---|---|---|
| TP00798 | 0.818 | 973.55 | 795.99 | Premium Bingers | 1 |
| TP02346 | 0.727 | 1,012.06 | 735.79 | Premium Bingers | 1 |
| TP02228 | 0.583 | 1,194.10 | 695.89 | Premium Bingers | 1 |
| TP00923 | 0.532 | 1,298.76 | 690.81 | Premium Bingers | 1 |
| TP00986 | 0.705 | 908.66 | 640.20 | At-Risk Newcomers | 1 |
| TP00453 | 0.576 | 1,037.07 | 597.15 | At-Risk Newcomers | 1 |
| TP00061 | 0.689 | 866.39 | 596.67 | At-Risk Newcomers | 1 |
| TP01620 | 0.653 | 893.39 | 583.63 | At-Risk Newcomers | 1 |
| TP00188 | 0.657 | 784.09 | 515.33 | Loyal Mid-tier | 1 |
| TP02317 | 0.443 | 1,116.04 | 494.27 | Premium Bingers | 1 |
| TP01548 | 0.366 | 1,320.75 | 483.72 | Premium Bingers | 0 |
| TP01015 | 0.402 | 1,195.13 | 480.61 | Premium Bingers | 0 |
| TP00834 | 0.651 | 726.82 | 473.37 | At-Risk Newcomers | 1 |
| TP00447 | 0.443 | 1,059.25 | 469.76 | At-Risk Newcomers | 0 |
| TP02113 | 0.745 | 621.59 | 463.34 | Loyal Mid-tier | 1 |

This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D

### 1. Reliable client (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)`:
- builds the Bearer and Content-Type headers and the payload (model `openai/gpt-4o-mini`);
- returns the text only on 200;
- retries on 429 only, at most 3 times, waiting 0.05 × 2ⁿ seconds before retry n;
- raises `LLMError` at once for 400, 401 and 404;
- prints a note when finish_reason is "length";
- switches to `requests.post` and the real URL when `LLM_MODE=live` is set (see Overview).

`mock_llm.reset()` is called before each demonstration.

| Demo | Result |
|---|---|
| (a) no Authorization header / wrong URL | 401 / 404 |
| (b) max_tokens=3 | finish_reason "length", text "I am" |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) with the earlier turn "My name is Asha." plus an assistant reply | "Your name is Asha." (the model only knows what is in the messages list) |
| (d) 30 calls after a reset | 3 rate-limited responses recovered, 33 calls to post in total |

### 2. Prompt design and few-shot classification (146 readable tickets)

The chain is `ChatPromptTemplate | llm function | StrOutputParser()`.

| Prompt | valid labels | correct | accuracy | rate limits recovered |
|---|---|---|---|---|
| weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 / 146 | 0 | 0% | 18 |
| strong zero-shot (role, task, 4 labels, "only the label", no new labels) | 146 / 146 | 123 | 84.25% | 18 |
| few-shot (strong + 13 examples as `Ticket:` / `Label:`) | 146 / 146 | 142 | 97.26% | 18 |

The weak prompt returns sentences ("This looks like a cancellation ticket because…") instead of labels. Results are in `outputs/ticket_classification.csv`.

The four tickets few-shot still gets wrong:

| ticket | true | predicted | text |
|---|---|---|---|
| T0041 | plan_change | billing | My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | cancellation | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | cancellation | I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | cancellation | I do not want to cancel, but there is no signal since last night. Please help. |

What they have in common: each mentions two intents, the real request plus a second topic in passing (sometimes negated, as in "I do not want to cancel"). To fix them, I would add mixed-intent examples to the few-shot set and tell the model to label the customer's main request while ignoring topics mentioned in passing or negated. Tickets where two labels score close could also be routed to a human.

Chain-of-thought is worth its extra tokens when the label needs multi-step reasoning, for example weighing several clauses, negations or policy conditions. Here the labels are short and keyword-driven, and few-shot already reaches 97%, so the extra reasoning tokens would add cost and latency for almost no gain.

### 3. Validated extraction (`TicketRecord` + `PydanticOutputParser`, 150 tickets)

Pydantic on hand-made inputs:

| Input | Result |
|---|---|
| urgency="3" | coerced to the integer 3 |
| urgency=9 | ValidationError, field `urgency`, type `less_than_equal` |
| category="refund" | ValidationError, field `category`, type `literal_error` |

The pipeline is `prompt (system with TICKET EXTRACTOR + format instructions via .partial; human = ticket text only) | llm | parser`. On a parse failure it retries up to 2 times, appending the bad reply plus a `VALIDATION ERROR: …` user message.

| Outcome | Count |
|---|---|
| valid on first attempt | 118 |
| valid after one retry | 28 |
| manual_review (T0018, T0059, T0104, T0141 – the four `...` tickets) | 4 |
| first-attempt failures | 32 |
| – not valid JSON | 16 (12 wrapped in chatty prose such as "Sure! Here is the extracted record: {'subscriber_id': …}", 4 unreadable tickets) |
| – valid JSON that breaks the schema | 16 (6 with urgency 7, 10 with a category outside the list, e.g. "Billing Issue") |
| rate-limited responses recovered | 23 |
| valid records with wants_refund true / null subscriber_id | 31 / 75 (of 146) |

The run never crashes. The results are in `outputs/ticket_extractions.jsonl`, one line per ticket with ticket_id, status, attempts and record. In production, manual_review tickets would go to a human queue with the raw text and the last error attached, get a default SLA, and be counted on a dashboard. A rising manual_review rate is an early signal that the prompt or the model has changed.

### 4. Retrieval-augmented policy assistant (`rag.py`, `part_d4_rag.py`)

**Embedding backend used for the numbers below:** `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`. The collection is an in-memory Chroma collection with cosine distance, and similarity = 1 − distance.

**Chunks (400/60):** 13 in total: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.

| Retrieval evaluation | Value |
|---|---|
| answerable: correct file in top 3 | 12 / 12 |
| answerable: top-1 file correct | 12 / 12 |
| answerable top-1 similarity range (mean) | 0.334 to 0.637 (mean 0.514) |
| unanswerable top-1 similarities | 0.069 (cricket), −0.047 (recipe), 0.295 (student discount), 0.304 (roaming) |
| keyword baseline top-1 correct | 9 / 12 |

Meaning-based search wins because the questions are phrased in customer language ("top-up", "money", "extra channel packs") while the policies use company terms ("recharge", "amount", "add-on packs"). Embeddings place these close together; word overlap cannot. The keyword baseline misses 3 of 12 for exactly that reason, often falling back to the cancellation file. Among the unanswerable questions, "Is international roaming available on the mobile app?" (0.304, nearest chunk in the plan-change policy) comes closest. It reads like a question about what a plan includes, which is what that policy describes, but no policy mentions roaming. "Does the company offer a student discount?" (0.295) is a close second, because "discount" pulls it towards the retention-offers policy, whose discounts apply only to High-risk subscribers.

**Threshold:** midpoint between the lowest answerable (0.334) and the highest unanswerable (0.304) top-1 similarity = **0.319**. The window is only 0.030 wide, so a different embedding build could move a borderline question across it. On this run no question flipped: all 12 answerable questions pass the threshold and all 4 unanswerable ones are rejected.

**Grounded vs ungrounded** (`outputs/rag_eval.csv`):

| Result | Value |
|---|---|
| grounded answers containing the expected fact | 12 / 12 |
| unanswerable questions given "I don't have enough information to answer that." | 4 / 4 |
| ungrounded prompt | every question gets the same invented answer: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." |

**Chunk size 200/30:**

| Result | 200/30 | 400/60 |
|---|---|---|
| chunks | 25 | 13 |
| expected fact in top-3 chunks | 11 / 12 | 12 / 12 |
| grounded answers containing the fact | 8 / 12 | 12 / 12 |

Some cash-refund answers still come back as fragments with stray text (chunk boundaries cut the sentence), but the expected fact is present. At 200 characters a chunk holds roughly one or two sentences and often cuts a sentence in half, so the part that matches the question and the part that holds the fact end up in different chunks. Retrieval then returns the matching half, and the assistant can only quote a fragment that lacks the number.

### 5. Retention Copilot (`copilot.py`)

For each of the 15 priority subscribers, `build_brief`:
- reads tenure and failed recharges from SQLite with SQL;
- rebuilds the feature row with the shared `features.build_features` (None → NaN) and re-scores it with `outputs/churn_model.joblib`, asserting agreement with the file to 4 decimals (all 15 pass);
- assigns the risk band (High ≥ 0.40, Medium ≥ 0.20, else Low) and reads the segment;
- retrieves the top 3 policy chunks for the query `retention offer for a {band} risk subscriber with {tenure} months tenure and {n} failed recharges`;
- calls the model with a `RETENTION BRIEF` system message and a `FACTS:` / `POLICY CONTEXT:` user message;
- validates the reply with the Pydantic `RetentionBrief` model plus consistency checks (subscriber_id and risk_band must match what was sent, and policy_source must be a real policy file), using parse-and-retry as in task 3.

Results:
- Valid briefs: 15 / 15, all consistent, all citing `retention_offers_policy.txt`.
- Per risk band: High 14, Medium 1. TP01015 scores 0.4021, right on the 0.40 cut-off, and falls into High on this build. The brief's reference build has it as Medium (13 / 2).
- Per action: free add-on pack for 2 months 6, auto-renew setup call and 7-day grace 4, loyalty discount 15% 4, "No retention offer applies" 1.

| Rule (from retention_offers_policy.txt) | Subscribers |
|---|---|
| High and ≥ 3 failed recharges → auto-renew setup call + 7-day grace extension | TP00798, TP02346, TP00188, TP02113 |
| else High and tenure ≥ 12 months → loyalty discount of 15% on the next three recharges | TP02228, TP00923, TP02317, TP01015 |
| else High → free add-on pack for 2 months | TP00986, TP00453, TP00061, TP01620, TP00834, TP00447 |
| Medium / Low → no offer, keep monitoring | TP01548 |

Every brief's recommended action matches this rule (checked in code). The full briefs are in `outputs/retention_briefs.jsonl`.

## Limitations and Next Steps

1. **Synthetic data.** All subscribers, tickets and policies are generated by a script with known relationships, so real data would be noisier and the scores here are optimistic. *Next:* validate on real exports.
2. **A single time window.** The model is trained and tested on one month (April 2026), so it cannot show whether churn drivers drift over time. *Next:* use a rolling, time-based backtest across several months.
3. **A deterministic mock instead of a real LLM.** Classification, extraction and answer quality reflect the mock's rules, not a real model's behaviour. *Next:* rerun with `LLM_MODE=live` and re-measure.
4. **A test-set-based priority list.** The revenue-at-risk list ranks subscribers whose outcomes are already known, so it illustrates the method rather than forecasting. *Next:* score the current subscriber base each month and track hit rates.
5. **Thin retrieval-threshold margin.** About 0.03 separates the answerable and unanswerable similarities, so one rephrased question could flip. *Next:* add more evaluation questions, a reranker, or a "low confidence → human" band.
6. **Risk-band edge cases.** A probability near 0.40 (TP01015) changes the offer when the library build changes. *Next:* add a margin band or human review near the cut-offs.
7. **Fixed-size character chunks** can split sentences. *Next:* chunk on sentence boundaries.
