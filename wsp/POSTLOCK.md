# Supplemental checks after the freeze

These are explanatory analyses of the frozen model. They do not reopen model selection. The predeclared model and outcomes are in [DECISION.md](DECISION.md). The supplements live outside the primary [lock](evidence/LOCK.json). No benchmark input, answer or outcome is used by the mechanism experiments.

## Do later computations matter?

I chose this additional experiment after looking at the development [residual decomposition](evidence/propagation-edited.json), before any BFCL scores. Most of the logit movement appeared after the last directly changed block, especially in block 27. A decomposition adds up the contributions on two different trajectories. It cannot show what happens if later blocks are prevented from reacting to the intervention.

The [clamp experiment](late_path.py) holds the prefix cache and input tokens constant. Capture all unedited attention outputs and MLP outputs at the **last input token**, before residual addition. Run the edited weights there with one of the following sets of updates replaced by the original outputs. Use all blocks after the final weight change (21 through 27), or block 27 alone. Within each window, replace attention updates, MLP updates, or both. All remaining operations are computed normally. A repeat of the original calculation must reproduce its logits bit for bit. The procedure only measures a next-token decision. No patched activations take part in free generation, validation or BFCL evaluation.

Compare the signed decision margins for xLAM development opening decisions, the empty and nonempty argument positions, the argument separators and final fields on bundles, and continuation and stop positions on the waiting tasks. Report the original and edited runs, each single clamp, the joint clamp and their interaction. Show the original false starts and missed starts separately. An intervention may change later normalization, residual magnitudes and the competing token, so site effects need not add. The fixed original prefix removes another causal route measured separately in [the cache experiment](sites.py). These are development diagnostics.

## When the answer is prose

On the previously designated transfer sets, audit all changes from a spurious call to a structurally correct abstention, and the reverse. Manually check whether suppressed calls have simply been replaced by a claim of action or invented data. Separate this audit from the exact and usable response counts. Restrict content inspection to the independent data. Group related handwritten tests by domain to show whether a few templates or topics dominate. For the direct versus swapped capability contrasts, check that both ends of the pair are correct.
