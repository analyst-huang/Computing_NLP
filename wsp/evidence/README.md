# Reading the evidence

This directory keeps aggregate results and reproducibility metadata. There are no benchmark prompts or reference answers in these tables. The runner's raw response and scorer directories are local working data. The same original BFCL model label appears in all runs because that label selects the registered Qwen function-call handler. The identity of each checkpoint is its pair of shard digests in [the lock](LOCK.json).

## Start with the split and the lock

| File | Interpretation |
|---|---|
| [original.sha256](original.sha256) | Original nine model files, five benchmark scripts, fixed sample manifest and upstream commit marker |
| [design.sha256](design.sha256) | Early plan, initial prompt construction and xLAM input hashes |
| [environment.json](environment.json) and [inference.json](inference.json) | Runtime, handler path and unmodified run settings |
| [independent-splits.json](independent-splits.json) | Fingerprints and counts of the design, development and transfer tool prompts |
| [LOCK.json](LOCK.json) | Primary model, predeclared controls, checkpoint hashes, evaluation scopes, source and development evidence digests |
| [bitcheck.json](bitcheck.json) | Separate NumPy reconstruction of the affected BF16 tensors, for all frozen variants |
| [reconstruction.json](reconstruction.json) | Agreement of three materializations of the selected program |
| [geometry-edited.json](geometry-edited.json) | Actual parameter support, estimates of rounding error and remaining low-rank energy |

## Interpret comparisons

The file names `bfcl-<scope>-<base>-vs-<edit>.json` identify the paired comparison. Scope `single` includes all local single-turn cases. Scope `full` also includes multi-turn and memory. The fixed subset overlaps the full test. The accompanying CSV contains paired benchmark IDs, correctness indicators, error tags and structural summaries. Only test identifiers are retained. For multi-turn and memory rows, the single-turn parsing columns are empty.

* `gains` counts incorrect-to-correct and `losses` counts correct-to-incorrect transitions. Their difference is `net`. The delta in percentage points divides this difference by the number of paired questions.
* `paired_95_pp` resamples pairs within category. `cluster_95_pp` uses the grouping described in [the method](../METHOD.md). Token-level and exact test results are conditional on this environment. The intervals cannot capture all shared scenario and execution dependencies.
* The official scorer is the sole source of benchmark correctness. An unofficial `correct_clean` sensitivity count also requires balanced parsed markup or plain text and no truncation. `text` is a structural classification and can still include erroneous prose. `won_by_transition` and `lost_by_transition` describe simultaneous output changes. They do not by themselves identify a unique causal mechanism.
* `measured_components` preserves the weighting conventions of this BFCL revision. Each `contribution_pp` is the measured component change times its weight. The web component is unavailable. A locally produced overall CSV may fill missing categories with zero. Do not interpret such a row as an overall leaderboard measurement.

## Find a mechanism

| Prefix or file | What it measures |
|---|---|
| [Exploration index](../exploration/index.json) | Complete operation lists for the research variants. The corresponding factor bank is in the same directory. |
| `scope-*` and `trace-*` | Original-model decisions at controlled positions on independent prompts, or decomposition of the opening token |
| `plan-*` | Named algebraic interventions. Some planned alternatives were never evaluated. |
| `screen-*` | Comparisons with the original model at fixed reference prefixes. `ALL` counts positions, `complete` counts questions on which every checked position was correct. Neither is a generation score. |
| `bias-*`, `matched-*` | Constant margin shift on cached decisions. The number of false starts is matched on development only. |
| [overlap.json](overlap.json) | The three coefficient values per row are the original read vector, the read after dropping column 3903, and the read after reprojecting the other coordinates. |
| `paired-*` | Free generations scored against independent tasks. Strict types, exact argument keys and multiplicities. The summaries beginning `before_` refer to the original model. |
| `timing-*` | Free-generation opening decisions, eventual calls after prose, and gains in correctness |
| `rounds-*`, `effect-*` | Independent interactive tasks. Codes such as `1_args` denote the first failure at zero-based step 1. The effect variant fills declared defaults for execution. |
| `plain-*`, `hold-plain-*` and `ordinary-*` | Distribution changes on ordinary continuations and exact answers on separate ordinary questions |
| `propagation-*` | Blockwise differences with one fixed comparison token and normalization, followed by the actual margin shift |
| `sites-*` | Factorial cache experiment. Each vector is ordered as original, final-token edit only, earlier-prefix edit only, both. |

The `trial` suffix denotes an early dense single-matrix edit. `medium_pause` is the selected in-memory development variant, and `edited` refers to a reload of the physical primary checkpoint. The same input set may appear in overlapping reports. Never pool files by summing all rows that happen to share a suffix.
