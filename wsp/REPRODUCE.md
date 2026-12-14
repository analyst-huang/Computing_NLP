# Reproducing the experiment

Run these commands at the repository root. They use the existing environment. The pinned versions, original file digests and evaluation settings are in [environment.json](evidence/environment.json), [original.sha256](evidence/original.sha256) and [inference.json](evidence/inference.json). The existing BFCL installation resolves to the local source tree. Do not substitute a more recent benchmark version, a quantized model, a chat template from another release, a LoRA adapter or a different decoder when comparing numbers.

## Load or reconstruct the model

The primary checkpoint is a regular Transformers directory. The original remains at `models/Qwen3-1.7B`. Either point an existing loader at `models/Qwen3-1.7B-WSP` or reconstruct a fresh copy. No custom modeling code, runtime tensor hooks or special decoding are required. The repository's original runners contain a fixed model path, so they use [isolated project mirrors](evaluate.py) to change only the checkpoint. No in-place swap is needed.

```bash
PY=.venv/bin/python
"$PY" -m wsp.checkpoint verify wsp/release/primary models/Qwen3-1.7B-WSP
"$PY" -m wsp.checkpoint rebuild wsp/release/primary /tmp/qwen-wsp-copy --base models/Qwen3-1.7B
"$PY" -m wsp.checkpoint verify wsp/release/primary /tmp/qwen-wsp-copy
```

Use a fresh destination. Rebuilding refuses an existing directory or symlink. It requires the original nine files named in the recipe, the `wsp` package, the patch, the original digest list, PyTorch, NumPy and safetensors. No GPU, xLAM or BFCL data are needed to reconstruct the checkpoint. A separate bitwise arithmetic check is available with `"$PY" -m wsp.bits wsp/release/primary models/Qwen3-1.7B-WSP`. It uses NumPy and integer ties-to-even rounding. The checksum audit verifies the recipe, its FP32 factor archive, the original files, the layout of both shards and every tensor byte. The saved output shard hashes must match exactly. Only floating-point summary norms have a small tolerance for changes in CPU reduction order. Each standalone copy takes about 4 GB. To revert, use the original model directory again.

## Independently derive the vectors

The following route needs the same GPU software and BFCL's Qwen prompt formatter. It uses original handwritten inputs and the pristine model. It does not need the development response cache, BFCL task files, answer keys or any earlier adapter.

```bash
"$PY" -m wsp.derive wsp/release/primary wsp/release/opening \
  wsp/release/arguments wsp/release/no_sequence wsp/release/random
```

[derive.py](derive.py) runs fresh forward passes and checks each factor against the patch, including the low-norm unit choice. It also computes alternatives used during exploration. Exact equality of regenerated features can depend on batch shapes and GPU kernels. For bit-identical deployment use the packaged factors and verified base.

## Audit the study

```bash
sha256sum --quiet -c wsp/evidence/original.sha256
sha256sum --quiet -c wsp/evidence/design.sha256
"$PY" -m unittest -v wsp.test_protocol wsp.test_analysis
"$PY" -m wsp.integrity
"$PY" -m wsp.integrity --heavy --require-primary --require-controls
```

The default integrity check covers frozen scripts, release patches, the source snapshot of the analysis package and the upstream BFCL Python code used here. The last command also needs the local scratch directories, all materialized controls, both xLAM input files and complete evaluation event logs. The unit tests use artificial responses and independent prompts. The activation-cache orthogonality test skips when that optional scratch file is absent.

The [study plan](PLAN.md) fixes the data separation. [DECISION.md](DECISION.md) records the choice made before scoring. [LOCK.json](evidence/LOCK.json) identifies the frozen model set and immutable evidence. The lock is a local content manifest and process safeguard. It has no independent timestamp authority. `wsp.freeze` was used once to create that record. It refuses to replace an existing release.

## Inspect and replay exploratory interventions

```bash
"$PY" -m wsp.catalog
"$PY" -m wsp.catalog --list
"$PY" -m wsp.catalog --export trial/dense /tmp/qwen-dense-patch
"$PY" -m wsp.checkpoint rebuild /tmp/qwen-dense-patch /tmp/qwen-dense-model
"$PY" -m wsp.recheck watch/pause --data wait_dev bundle_dev
```

The [index](exploration/index.json) includes named interventions, sign reversals, permutations and combinations, including those eventually rejected. Two labels can encode the same operations. Some planned variants were never run. The `screen-*.json` files record which diagnostics were actually observed, in [evidence](evidence). The catalog stores only the vectors and operations. It does not redistribute prompts or reference data. `wsp.recheck` regenerates the diagnostic positions from scratch and compares against the stored report. Only labels in a matching screen are valid with this command. The xLAM diagnostics need the two existing files named in [design.sha256](evidence/design.sha256).

## Repeat the primary BFCL comparison

The full protocol needs ample GPU memory and can take hours. The two full dialogue runs should be made sequentially. Prepare a separate copy of the repository with the same original scripts, environment, `wsp`, config, checkpoints and pinned BFCL install. Start with an absent or empty `wsp/work` so that no generation can resume an earlier run. To keep original logs in place, the following commands instead use new run names. Results, memory snapshots and scorer logs stay below `wsp/work/bench/<run>`. A second invocation with an already used name may resume completed examples.

```bash
set -e
PY=.venv/bin/python
for name in base_repeat edit_repeat; do
  checkpoint=models/Qwen3-1.7B
  if [ "$name" = edit_repeat ]; then checkpoint=models/Qwen3-1.7B-WSP; fi
  for phase in single subset dialog score score-subset; do
    "$PY" -m wsp.evaluate "$name" "$phase" --checkpoint "$checkpoint"
  done
done
for scope in single subset full; do
  "$PY" -m wsp.benchmark "$scope" --base base_repeat --edit edit_repeat
done
"$PY" -m wsp.dialogue --base base_repeat --edit edit_repeat
```

The full scoring step checks coverage of all 20 local categories including the required memory setup work. The fixed subset uses the original partial scoring code. The supplementary `score-single` mode runs the same official scorer on the complete 13 single-turn categories after checking all expected IDs. It permits early results while the separate dialogue runner continues. The run configuration in the original scripts always uses the upstream model label. Check the model digest in each run's `evidence.json` for the actual identity. The wrapper refuses to evaluate an unfrozen model.

To repeat the controls, use a clean scratch copy so the standard names can be reused. First repeat the main comparison above with run names `base` and `edited`, changing the shell condition accordingly. In a clean scratch directory the controls have to be materialized once.

```bash
for name in opening arguments no_sequence random; do
  checkpoint="wsp/work/controls/$name"
  "$PY" -m wsp.checkpoint rebuild "wsp/release/$name" "$checkpoint"
  "$PY" -m wsp.evaluate "$name" single --checkpoint "$checkpoint"
  "$PY" -m wsp.evaluate "$name" score-single --checkpoint "$checkpoint"
  "$PY" -m wsp.benchmark single --edit "$name"
done
"$PY" -m wsp.benchmark single --base no_sequence --edit edited
"$PY" -m wsp.effects
"$PY" -m wsp.replay
```

[replay.py](replay.py) also checks prior original-model generations, if present, and compares the overlapping questions in the full and fixed runs. It excludes wall-clock latency from the fingerprints. [effects.py](effects.py) reports paired differences and their non-additive part, conditional on the set of interventions studied.

## Independent transfer and mechanism tests

These commands use the default local checkpoint names. They write reports under `wsp/evidence` and raw caches under `wsp/work`. Use a fresh copy to keep the archived reports intact.

```bash
mkdir -p wsp/work/probe
for phase in base edited compare; do
  "$PY" -m wsp.validation "$phase"
done
"$PY" -m wsp.geometry edited wsp/release/primary models/Qwen3-1.7B-WSP --cuda
"$PY" -m wsp.trace
"$PY" -m wsp.propagation edited wsp/release/primary models/Qwen3-1.7B-WSP
"$PY" -m wsp.sites edited wsp/release/primary models/Qwen3-1.7B-WSP \
  xdev dev syntax_empty_dev slot_dev bundle_dev wait_dev polarity_dev
```

The validation command scores the disjoint xLAM set, unseen synthetic domains, simulated interactive workflows and ordinary prompts. The geometry check compares the actual BF16 edits with their FP32 specifications and checks CPU and GPU agreement. The trace and cache experiments are diagnostic forward passes on independent inputs. They never participate in generation for BFCL.

To regenerate the paired outcome and mechanism figures after the analyses finish, run `"$PY" -m wsp.figures all` with Matplotlib 3.10.9. The plot labels refer to the full run. The fixed subset overlaps that run and is always reported separately.

## Supplemental diagnostics

The [additional checks](POSTLOCK.md) were specified separately after locking the model. They use only development or transfer inputs. The first command verifies the supplementary plan and code. The remaining commands require the original environment. Run the transfer analysis after both validation generations.

```bash
sha256sum -c wsp/evidence/supplement.sha256
"$PY" -m wsp.late_path
"$PY" -m wsp.transfer_audit --check-structure
"$PY" -m wsp.transfer_audit
```

The last command writes the cases for manual inspection locally under `wsp/work/review-prose.jsonl` and `wsp/work/review-failures.jsonl`. The distributed table uses response digests to identify the exact abstentions reviewed.

## Recheck reported counts with only Python

After extracting the study archive, run `python3 -m wsp.audit_results` from the directory that contains `wsp`. The script needs Python 3.10 or later and uses the standard library. It checks sealed study files, label consistency for identical model runs, the agreement of provisional and full single-turn scoring, transition counts, all intervention totals, exact paired tests and the observed weighted components. It recomputes weights using rational arithmetic. Run `sha256sum --quiet -c SHA256SUMS` to verify every file in the extracted study. The CSV labels are outputs of the official checker. Recreating those labels from predictions still requires BFCL and the pinned evaluation environment.

The separate post hoc phrase audit uses `python3 -m wsp.workflow_audit` after both simulator runs. Its assumptions and the manual review are described in [TRANSFER.md](TRANSFER.md) and [PROSE.md](evidence/PROSE.md).

For the additional transfer and geometry checks on the same four control checkpoints, first materialize all controls and complete the original and edited transfer runs. These are post hoc diagnostics. They reuse the same independent prompts and decoder. The script checks each identity against the original lock.

```bash
for tag in opening arguments no_sequence random; do
  "$PY" -m wsp.geometry "$tag" "wsp/release/$tag" "wsp/work/controls/$tag" --cuda
  "$PY" -m wsp.transfer_controls "$tag"
done
"$PY" -m wsp.transfer_controls compare
```

## Portable patches

The local `wsp/dist` directory contains one small archive per locked model variant and a separate study archive. The study already contains every patch in uncompressed form. To recreate the small archives from those files, run the commands below. The last command tests each small archive by extracting it into an isolated directory, rebuilding a fresh copy from the original and comparing the resulting nine files. It requires about 4 GB of temporary space per sequential check.

```bash
"$PY" -m wsp.package patch
"$PY" -m wsp.package_controls --rebuild
(cd wsp/dist && sha256sum -c *.zip.sha256)
```

For a specific control, substitute its name in both occurrences of `opening` in the following command and choose a fresh destination. All variants take the pristine model as input. Never stack the programs on top of each other.

```bash
"$PY" -m wsp.checkpoint rebuild wsp/release/opening /tmp/Qwen3-1.7B-WSP-opening --base models/Qwen3-1.7B
```

## Dialogue resumption

See [the post-lock operations note](RESUMPTION.md) for crash recovery, retained evidence, limitations of asynchronous restarts and the coverage guard. The full commands above require a successful dialogue invocation and all IDs. The separate coverage diagnostic cannot generate an overall score.

