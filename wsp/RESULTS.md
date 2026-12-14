# Results of the original frozen experiment

## Did the edit improve tool use?

On the specified local single-turn BFCL v4 comparison, **the primary edit did not show an improvement**. The principal gain was a reduction in calls to unsupported tools. Incorrectly omitting needed calls and information offset it. The single-turn result concerns the 13 categories of the existing local runner. Online search is outside this protocol. No result here is a leaderboard score.

| Paired comparison | Original | Primary | Fixed | Broken | Net |
|---|---:|---:|---:|---:|---:|
| [BFCL single-turn](evidence/bfcl-single-base-vs-edited.json), 3,641 | 2,786 | 2,782 | 61 | 65 | −4 |
| [BFCL fixed subset](evidence/bfcl-subset-base-vs-edited.json), 366 | 299 | 298 | 5 | 6 | −1 |
| [Independent free prompts](TRANSFER.md), 1,904 | 1,354 | 1,421 | 87 | 20 | +67 |

The fixed subset overlaps the full single-turn evaluation. It was generated separately under its own original batch membership. The independent prompts use strict typed argument comparison on self-contained tool tasks. They have their own distribution and scoring rule. Do not pool the rows.

The single-turn change is **−0.11 percentage points**, from 76.52% to 76.41%. The category-stratified paired 95% interval is −0.71 to +0.49. Grouping related live requests by function documentation gives −0.73 to +0.52. An exact two-sided paired test gives p = 0.789. A gain of 38 on 1,124 irrelevant requests coexists with a loss of 41 on 2,501 structural call checks and one loss on 16 relevance requests. In particular, some changes to the output merely traded one kind of failure for another. The [transition analysis](SINGLE.md) accounts for every change in correctness.

The [opening-only control](release/opening/recipe.json) passed 2,801, gaining 50 and losing 35. The +0.41 point estimate has a paired interval of −0.08 to +0.91. The opening control improved the count of correct abstentions and lost required calls. It was one of four frozen comparisons. Picking a new primary or changing a coefficient on that basis would use test information. No such choice was made. [Comparison of interventions](CONTROLS.md)

## What should we infer from the independent work?

The chosen program added 64 successes on 1,424 handwritten tasks and three on 480 independent xLAM requests. On 72 closed-loop simulated workflows it raised strict completions from 43 to 54 and execution-equivalent completions from 50 to 65. Successes depended on whether the tool reply was actually available before issuing the next call. The remaining missed actions, reversed conditions and [misleading confirmations](evidence/PROSE.md) are important limitations of syntax-based scoring. These data do not establish general language quality, robustness to new services or authorization to act.

One mechanism is amplification by unchanged computations. On 19 independent openings of unsupported calls the mean margin moved by −4.68, although the immediate change through block 16 was just +0.005 in a fixed readout. On seven applicable requests the model had already missed, it pushed in the wrong direction by another −11.10 on average. [Readout, intervention and restoration evidence](CAUSAL.md) explains why checking only the direction written to the residual stream can miss important behavior.

All numbers above come from the frozen checkpoint and its recorded controls. The secondary qualitative and mechanistic analyses are tagged [after the freeze](POSTLOCK.md). The experiment never used a benchmark prompt, answer or verdict as input to weight design. The local scorer handled benchmark reference answers. All comparisons use the repository's original runner files, tokenizer, model precision, generation settings and checker.
