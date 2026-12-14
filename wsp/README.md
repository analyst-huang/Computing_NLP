# Programming tool use in Qwen3-1.7B

The frozen three-part edit improved several hand-built tool tasks but did not improve the primary BFCL v4 comparison. It answered **2,782 of 3,641** single-turn cases correctly, four fewer than the original. A predeclared control that changed only the opening decision gained 15. These two results refer to different checkpoints. Both paired intervals include zero.

[Results and limits](RESULTS.md) · [Before scoring](DECISION.md) · [Sealed files and checkpoints](evidence/LOCK.json) · [Reproduction](REPRODUCE.md)

![Paired single-turn differences for each frozen checkpoint, including wins and losses](figures/controls.png)

## Use the checkpoint

The source directory in this workspace is `models/Qwen3-1.7B`. The edited copy is `models/Qwen3-1.7B-WSP`. Use either with the same unmodified model loader. All changes are materialized as standard BF16 weights. Keep the original for rollback. The small [primary patch](dist/Qwen3-1.7B-WSP-patch.zip) includes the numerical factors, verification code and instructions for reconstructing a copy from the specified base. [Archive checks](evidence/patches.json) include the controls.

From the repository root, verify the primary copy with

```bash
.venv/bin/python -m wsp.checkpoint verify wsp/release/primary models/Qwen3-1.7B-WSP
```

The [recipe](release/primary/recipe.json) and [manifest](release/primary/manifest.json) describe all changes. The program alters 677,550 entries in four MLP tensors out of 1,720,574,976 distinct parameters. All 311 tensors with 2,031,739,904 stored entries were checked. The input and output embeddings share one parameter array in memory and have two identical copies on disk. No training, probe fitting or gradients were used. No runtime hook, decoding rule, prompt change or model-code change is required.

## Follow the evidence

| Question | Where to look |
|---|---|
| How were the data and tests separated? | [Plan](PLAN.md) and [independent split audit](evidence/independent-splits.json) |
| How do the weight operations work? | [Method](METHOD.md), [exploration journal](JOURNAL.md) and [frozen choice](DECISION.md) |
| Where does a change in a hidden vector become a change in behavior? | [Causal interventions](CAUSAL.md) and [scope of later tests](POSTLOCK.md) |
| What changed in BFCL? | [Single-turn analysis](SINGLE.md), [paired CSV](evidence/bfcl-single-base-vs-edited.csv) and [controls](CONTROLS.md) |
| Does it transfer to other tasks? | [Independent generation, closed-loop sessions and language checks](TRANSFER.md) |
| Can a seemingly correct abstention still mislead? | [Qualitative review](evidence/PROSE.md) |
| How do I check the artifacts or reproduce runs? | [Commands, dependencies and audits](REPRODUCE.md) |

The later mechanistic experiments live in the separate `miwsp` directory. They start from the original checkpoint. The primary, the four controls and their comparisons here stay fixed.
