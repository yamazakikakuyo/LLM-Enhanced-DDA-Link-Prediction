# Post-hoc fold analysis for LLM-Enhanced-DDA-Link-Prediction

Manuscript §4.3.2 and Table 9 compare the strongest reference single-embedding configuration (`reference_biobert`, GPT-4 + BioBERT) with the updated single-embedding configuration (`updated_small`, GPT-4o + `text-embedding-3-small`). This exploratory comparison uses the original held-out scores from the main experiments. Counts, fold assignments, predictions, and logs must come from authentic inputs or the verified split reconstruction described below.

Verification of Table 9 is pending the four historical `result.csv` inputs and their run and split provenance. In a local empty-archive check, notebook 05 blocked all four target runs and produced zero paired results. [Validation report](../VALIDATION_REPORT.md)

## Run notebook 05

1. Stage the four upstream `data/<dataset>/drug_dis.csv` matrices. Stage the four historical `result.csv` matrices from the target configurations under `assets/historical/` or set `SOURCE_ROOTS` to the original archive(s). The prediction matrices must be headerless with one value per drug–disease pair in label-matrix order. Keep the archived files intact.
2. Set `RUN_INVENTORY = True` and run through the inventory cell. The notebook reports readable sources, candidate predictions and split files, checkpoints, and overall scores found in logs. Candidate matches require all six paper metrics to agree to three decimal places. A metric match is evidence to investigate alongside the run's inputs and history.
3. Set `RUN_PATHS` explicitly for nonunique candidates and specify the verified original seed in `SEEDS`. After verifying run identity, add its `(dataset, configuration)` key to `CONFIRMED_RUNS`. Supply its headerless CSV or `.npy` fold-ID matrix with values 1–5 in `SAVED_FOLD_IDS`, or add that key to `CONFIRMED_RECONSTRUCTION` after confirming the original data order, split procedure, and seed. Both runs in a pair must have identical fold assignments.
4. Set `RUN_FOLD_ANALYSIS = True` and run from the configuration cell onward. Inspect `pooled_verification.csv` and `blocked_runs.csv` before using `fold_metrics.csv`, `fold_summary.csv`, `paired_fold_differences.csv`, or `paired_statistics.csv`. Per-run summaries can carry `provenance_confirmed=False`. Only verified pairs with confirmed provenance enter the paired test. Outputs and their audit ZIP are stored in `outputs/statistics/<timestamp>/`.

If a confirmed non-Hybrid run lacks `result.csv` but has all five original checkpoints and exact model inputs, `ENABLE_CHECKPOINT_INFERENCE = True` enables the CPU recovery route with compatible training dependencies. It runs evaluation and checks pooled agreement before saving recovered predictions. Hybrid checkpoint files alone lack weights for the layers held in ordinary dictionaries.

## Calculation

The original label matrix is enumerated in row-major order. `KFold(n_splits=5, shuffle=True, random_state=seed)` splits the positive and negative indices separately, and the corresponding folds are paired. Each fold's AUPR uses the same threshold-sampled, trapezoidal procedure as the original metric code. The notebook keeps the pooled metrics separately and reports fold mean and sample SD (`ddof=1`). Threshold-dependent fold metrics use a maximum-F1 threshold selected within each fold.

For each dataset let `d_i = AUPR_updated,i − AUPR_reference,i` across the five matched folds. Let `s_d²` be the sample variance of `d_i` and `r` the mean of the observed `n_test / n_train` ratios across the folds. The Nadeau–Bengio-style corrected standard error is `sqrt((1/5 + r) × s_d²)`. The notebook forms the approximate 95% interval using `mean(d) ± t_(0.975,4) × SE` and computes a two-sided t-test with four degrees of freedom. Holm correction adjusts the two raw p-values together when both are estimable. The test and interval concern the mean paired fold difference. The estimate is exploratory given the overlapping training sets, shared graph entities, configuration selection, and five paired observations.

## Values reported in manuscript Table 9

The following summary is transcribed from manuscript revision 17. Validation of this repository used synthetic metric checks and did not recalculate these historical results.

| Statistic | C-Dataset | F-Dataset |
| --- | ---: | ---: |
| Reference fold AUPR (mean ± SD) | 0.5771 ± 0.0147 | 0.4935 ± 0.0276 |
| Updated fold AUPR (mean ± SD) | 0.5819 ± 0.0172 | 0.4963 ± 0.0256 |
| Mean paired difference | 0.0048 | 0.0028 |
| Approximate 95% CI | [−0.0322, 0.0417] | [−0.0186, 0.0243] |
| Raw p-value | 0.738 | 0.733 |
| Holm-adjusted p-value | 1.000 | 1.000 |

Neither comparison reached statistical significance in the manuscript's exploratory analysis.

- Nadeau, C., and Bengio, Y. (2003). *Inference for the Generalization Error*. Machine Learning, 52, 239–281. [DOI](https://doi.org/10.1023/A:1024068626366)
- Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure*. Scandinavian Journal of Statistics, 6(2), 65–70. [JSTOR](https://www.jstor.org/stable/4615733)
