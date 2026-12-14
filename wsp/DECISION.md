# Decision before BFCL scoring

I selected `medium_pause` from [the final panel](evidence/plan-finalists.json). This is the sole primary candidate. I committed to it while the final independent free-generation counts were still finishing, before generating any edited BFCL responses or seeing any BFCL scores. The final independent counts in this record were filled before the seal. The study never uses BFCL outcomes to choose between the primary and the controls.

## The program

* Add 0.5 times the guarded 128-coordinate unsupported-versus-supported write to block 16.
* Add 0.375 times the guarded 128-coordinate omit-versus-keep write and then 0.375 times the guarded 128-coordinate empty-versus-nonempty write to block 20.
* Replace block-16 channel 3903's gate row, up row and down column with the dependency program, scaling the three packaged vectors by 1, 8 and 0.09375. The down vector already includes division by SiLU(6). The resulting waiting strength is 0.75.
* Apply these six operations to a fresh copy of the original weights in the given order. Round each operation back to BF16. At the one overlapping block-16 column, the final replacement takes precedence. The exact [recipe](release/primary/recipe.json), [factor bytes](release/primary/factors.safetensors) and [tensor audit](release/primary/manifest.json) define the checkpoint. [The method](METHOD.md) and [the experiment log](JOURNAL.md) describe the causal reasoning and failed alternatives.

## Evidence for choosing it

The vector construction used 624 handmade prompts. All the names below describe independent stimuli. There were 2,000 development prompts in the comparison panel, plus interactive and other targeted diagnostics. The 1,904 later transfer prompts were held out from model inference and edit decisions. The three panels have disjoint formatted prompts and lowercase tool names. Six histories reappear in development and transfer with different schemas. I will also report the sensitivity of transfer results to excluding all 12 affected rows. [Input counts and digests](evidence/independent-splits.json).

* The weaker and intermediate closing strengths both yielded 49/72 strict, 59/72 execution-equivalent completions in the interactive development check, versus 41 and 46 originally. The strongest version reached 51 strict but still 59 execution-equivalent. It broke the `arguments` separator in a demonstrated case.
* The intermediate coefficient guarded that separator and improved the empty-object, slot and bundle results over the weaker variant. The higher coefficient improved bundles slightly more at the demonstrated syntax cost. Reprojecting the opening edit off the overlapping channel lost a previously correct applicable opening. Relocating the waiting cell weakened the improvement on dependent calls.
* The extra polarity program generalized unevenly across negations and increased false actions. It changed 10 or 11 out of 598 top tokens on ordinary continuations depending on layer. The selected program changed seven, with mean KL divergence 0.00189 nats. Weak extra checks on ordinary text cannot establish general language preservation.
* The selected program is not a solution to general planning. Missed calls after a reply, omitted requested fields, value changes, unsupported claims and spurious actions are live concerns. The condition panels are included in the total even where performance declines.

### Final development readout

The [paired panel](evidence/paired-medium_pause-xdev-dev-flow-mix-arg-slot_dev-empty_dev-bundle_dev-dep_dev-wait_dev-if_dev-polarity_dev-prod_dev.json) moved from 1,470/2,000 to 1,548/2,000, with 91 wins and 13 losses. Rejecting truncations and unwrapped JSON reduces the edited count to 1,547. The number of exact applicable responses rose from 922 to 982 of 1,340. The number of correctly structured abstentions rose from 548 to 566 of 660. Extra-field errors declined from 144 to 100 and responses with too many calls from 41 to 14. There was a cost. Missing fields increased from eight to 12 and missed calls from 127 to 133. On the 416 later conditional and timing challenges the net gain was only three, including declines of two and one on the two pure comparison panels. These are development observations, neither test scores nor independent statistical samples.

The 677,550 modified BF16 entries span four tensors. The primary has been rebuilt through three routes and all nine files matched. An independent NumPy arithmetic check found no mismatches for the primary or the four controls. I also rechecked the CPU and CUDA implementation of the writes and replayed fresh independent diagnostics from the archive. [Reconstruction](evidence/reconstruction.json), [independent arithmetic](evidence/bitcheck.json), [geometry](evidence/geometry-edited.json) and [forward replay](evidence/recheck.json).

## Fixed evaluation and interpretation

* The primary endpoint in [the plan](PLAN.md) is the paired change in total correct over the complete 13-category single-turn set. Use the original greedy BF16 runner and official checker for 3,641 cases. Report differences in percentage points, correct counts, gains and losses. The primary is fixed even if a control or the unedited model scores higher. No BFCL-based model selection, coefficient adjustment or decoder changes are permitted.
* Also run the unmodified asynchronous dialogue runner on the primary and base models. Report each of the four multi-turn and three memory categories. Prerequisites must be generated in separate per-model state directories, included in coverage checks and excluded from the denominator of scored questions. Report the raw pooled total across the 20 measured categories. Keep the original 366-case run as a separate, overlapping comparison. Do not add its counts to that total.
* Report the observed official components separately using the pinned BFCL helper functions. In this version, non-live AST, live AST and irrelevance each have weight 0.1, multi-turn 0.3 and memory 0.2. Live relevance is reported separately. Web search represents the remaining weight 0.2 and is outside the repository's evaluation. Do not impute it. If reporting a combined weighted change, identify it as the contribution of the measured terms, with no claim of a full leaderboard score.
* Use exact paired discordance tests and 20,000 paired bootstrap draws, stratified by category. Include the sensitivity analysis that groups related live queries by function-document index within category. These intervals do not measure run-to-run variability. Comparisons outside the primary endpoint are descriptive. Dialogue timing, batching, shared memory setup and related questions can create additional dependence. If the remaining time supports a complete additional pair of dialogue runs, repeat in fresh directories regardless of the direction of the results. Keep the original pair as the primary measurement and report any repetition separately.
* Audit changes in parseability, untagged whole-response JSON, truncation, call counts, keys and values without changing official labels. A stringent secondary single-turn count excludes nonstandard or truncated outputs even if the scorer accepts them. The plain-text audit cannot tell whether an unsupported factual claim was true.
* After sealing, measure transfer with unseen synthetic domains, new interactive sessions, 480 xLAM prompts disjoint by tool name from development, and 72 ordinary prompts without tools. Report changes in conditional behavior, endpoint errors and adverse language shifts. The 598-token general text screen is reused as a deployment check, so it is a development measurement. Compare a constant opening offset fixed on xLAM development using cached margins alone. Decompose the final patch's effects on independent prefixes using paired activations and cross-model prefix caches. None of these diagnostics participate in BFCL generation.

## Frozen interventions

| Label | Intervention | Purpose |
|---|---|---|
| `base` | Original checkpoint | Reference for every paired measurement |
| `edited` | One preselected program | Primary deployable checkpoint |
| `opening` | Only the sparse block-16 addition | Effect of changing the decision to call |
| `arguments` | Only the two block-20 additions | Effect of changing argument completeness |
| `no_sequence` | All three sparse additions | Joint effect before replacing the waiting cell |
| `random` | Same input reads, gates, up vector and scales as the full program, with the residual write coordinates permuted | Control for direction specificity |

The four diagnostic variants receive the identical complete single-turn evaluation. I will compare the net change of the full program against `no_sequence` and the non-additive part of combining `opening` and `arguments`. In the random control I use a single fixed permutation with seed 31919 on each write, preserving its unrounded norm and the geometric relationship among writes. BF16 rounding and the old cell's removal can affect the realized norm. A single permutation does not establish a null distribution.

At the time of the decision, only original-model generation jobs had been started on BFCL. I monitored job health and coverage counts. No scores, model completions, BFCL tasks or reference contents were used to choose these weights. The [lock](evidence/LOCK.json) records the precise checkpoint hashes before starting any edited BFCL generation, official scoring or independent holdout inference. The independent study data were authored or taken from the existing xLAM selection as documented in [the journal](JOURNAL.md).
