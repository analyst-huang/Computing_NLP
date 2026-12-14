# Programming the feed-forward weights

## Three decisions inside a tool request

Consider a service with a lookup operation and a shelf assignment operation. A user wants site B to have the same shelf as site A. In a handwritten test the original model emitted the following two calls together.

```text
current_factory_shelf(site="Shale-23")
file_factory(site="Shale-92", shelf="Shale-23")
```

The second call has a plausible schema and an impossible justification. The model copied a site identifier into the shelf field before the lookup returned. On this test the early waiting edit emitted the first call and stopped. The paired counterexample supplies a literal shelf and asks for the two independent calls together. A blanket ban on parallel calls would fail that test. The separate [interactive evaluation](rounds.py) checks whether the model also resumes after a result.

There are three opportunities for a mistake. The model can open a call with no usable service, add fields that the user never specified, or open a second call before it knows the argument. I used a different weight operation for each. All indices below are zero-based.

## Arithmetic for the sparse additions

For the original block, let h be the post-attention RMS-normalized residual, z its gated MLP activation, and D the matrix `mlp.down_proj.weight`. Qwen forms

\[
z = \operatorname{SiLU}(G h)\odot (U h),\qquad r_{out}=r_{mid}+D z.
\]

A direct update \(D'=D+\alpha a k^\top\) contributes \(\alpha a(k^\top z)\) with this input fixed. The coefficient depends on the current token and its context. Downstream attention, normalization and nonlinearities can change the final effect. The intervention is active at every position including the prompt.

1. Use the original model on paired handwritten cases. Record z and the residual after the block at positions before the decision being studied. At later positions the preceding tokens come from the independent reference string. No sampling or parameter update occurs during that observation.
2. Construct the write vector a as the difference of two mean post-block residuals. Define a target activation mean m and a list of control means. If Q is an orthonormal basis for those controls, compute \(v=m-Q(Q^\top m)\) and \(k=v/(v^\top m)\). The projection uses QR in FP64. Means and stored factors use FP32.
3. Keep the 128 largest absolute coordinates of the initial read vector. Recompute the projection inside that support and set the remaining coordinates to zero. During the syntax repair I kept the support fixed and added extra control means. These included the separator following the function name. The opening edit also protects calls with optional arguments.
4. Apply operations in the order in [recipe.json](release/primary/recipe.json). Convert the affected weight matrix to FP32, add the scaled FP32 outer product, then store BF16 after **each** operation. Combining the two block-20 writes before rounding could give a different checkpoint.

Before rounding, the auxiliary scalar has mean one at the target centroid and zero on the specified controls. It can be negative on other inputs. The largest absolute inner product on the added protected centroids was below 3 × 10⁻⁸. This does not hold per example or after BF16 quantization. [Protected coordinates](evidence/guard-features.json) and [the implementation](boundary.py) give the exact profiles.

| Read position | Block | Target | Contrast written into the residual |
|---|---:|---|---|
| Before the response | 16 | Unsupported capability, missing identifier or unavailable operation | Unsupported minus available |
| After an argument value | 20 | Field list should end | No further fields minus an explicitly requested field |
| Before the first argument | 20 | No supplied fields are needed | Empty minus nonempty object |

The paired opening inputs vary the available operation and the request separately. The field contrasts include an explicitly requested default as a positive reason to supply a field. The read directions and their guards are defined by [context.py](context.py), [derive.py](derive.py) and [boundary.py](boundary.py). All controls use the design domains. xLAM observations were used to compare candidate behaviors only.

## Programming an existing SwiGLU cell

The waiting operation replaces a single gate row, up row and down column at block 16, channel 3903. I chose the channel by minimizing the product of the original three vector norms. This is a parameter-space heuristic. It does not establish that the original cell was dispensable, so I measured the effect of silencing it.

* Let T be the mean h after the call-closing tag and B the mean at the other diagnostic positions. Use the same normalized projection as above, writing P(x | C) for the vector with unit read on x and zero read on C. The new gate row is \(6P(T\mid B)-8P(B\mid T)\).
* Let u read the mean of actions that depend on the first reply, after projecting out the control means for independent calls, simple lookups, already-available results, generic stop and continuation events, and background positions. The new up row is 8u.
* Let d be the mean post-block residual after a single completed lookup minus the mean when a second independent action should follow. The replacement down column is \((0.75/8)d/\operatorname{SiLU}(6)\).

The multiplication in the existing cell implements a conjunction. Moving a factor of eight from the down column to the up row balances their norms. The [implementation](watch.py) checks the BF16 exponent shift. The row and column replacements also remove the old cell's contribution. That deletion, BF16 rounding and interactions with the opening addition are part of the actual intervention.

**Composition matters.** The 128-coordinate opening read includes channel 3903. The later replacement takes priority and overwrites that column, so only 127 of those additive columns survive in the combined model. The two argument reads share 39 coordinates, leaving 217 columns in their union. The control without the waiting edit retains the complete opening write. Its difference from the combined model includes the original cell deletion and this overwritten column. [The overlap audit](evidence/overlap.json) reports the means with and without the column, and [separate interventions](disjoint.py) reproject the remaining coordinates or relocate the waiting cell.

All parameters of the attention blocks, RMS normalizers, token embedding and tied language head remain bit-identical. The [geometry audit](geometry.py) checks the support and reports the fraction of the realized change's squared norm retained by the nominal rank. The BF16 update can have higher rank than the FP32 recipe.

## How to interpret the tests

* A reference-prefix hit predicts the intended next token at a specified position. Several orders and serializations can be equally good. A missed opening can also be followed by prose and a valid call.
* Free generation on independent prompts uses the same greedy, non-thinking Qwen formatter, four prompts per batch and a 512-token limit. The strict comparator preserves multiplicity and JSON types while ignoring the order of calls and object keys. For an unsupported request it requires nonempty text without a parsed call or malformed tags. A second check also rejects truncation and unwrapped whole-response JSON calls. Neither grades the truth of a prose answer.
* The simulator runs calls against local state. A strict success requires the exact trace and nonempty final text. The second version accepts an omitted field and an explicitly specified schema default when their effects coincide. It continues the interaction from the actual emitted calls. It still rejects different argument values or extra calls.
* The constant-offset comparison subtracts a scalar from cached opening margins only. Its development threshold matches the number of false openings at the probed decision positions. It never changes the model or decoder. On held-out prompts the offset stays fixed.
* The [cache experiment](sites.py) uses a factorial design. Each model builds a prefix cache. Each cache is then read once with the original and once with the edited weights at the final input token. This separates a change local to that step from changes to earlier key/value states. All four runs see the same input tokens. The [residual decomposition](propagation.py) separately holds the output competitor and RMS denominator fixed and describes where the logit difference accumulates. That decomposition alone cannot establish that any later block is necessary.
* BFCL correctness always comes from its original scorer. The analysis reads error IDs and labels and classifies model responses. A response transition called `removed_arguments_only` requires matched function names and multiplicities, and one-to-one containment of each new argument set in an original set with the same typed values. The audit never substitutes its own judgement for the scorer's label.

For exact counts, paired gains and losses have to sum to the number of discordant IDs, and their difference must equal the change in correct answers. The exact two-sided McNemar test conditions on that discordance count. The 95% percentile intervals use 20,000 paired resamples with seed 89114. Category weights stay fixed at their observed sizes. A second calculation resamples shared function-document clusters within live categories using the index convention in BFCL's `utils.sort_key`. It preserves the items within each sampled cluster and renormalizes to the category size. These intervals describe sampling sensitivity. They do not estimate uncertainty from remaking the probes, selecting the intervention or rerunning asynchronous dialogues. The category-level tests and controls are descriptive and have no multiplicity adjustment.
