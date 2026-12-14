# What happens if the dialogue job crashes

This is a post-lock operations note. The original five launcher and scoring scripts are unchanged. So are the BFCL source, inference and scoring settings. The staging utilities are separate. Nothing here changes a weight or informs which model to test. No dialogue from a diagnostic run is submitted to the scorer.

## Failure modes

The dialogue driver processes up to sixteen independent workers, with memory tasks gated on their prerequisites. An exception in one worker can terminate the process before unaffected workers write their rows. A completed row can be resumed through the runner's own file-based mechanism. It will not automatically get past a failure that keeps recurring before any worker finishes.

Two exceptions were encountered. The original Qwen formatter can raise `KeyError: 'arguments'` while rebuilding a conversation. The decoder can also raise `ValueError: Context overflow` if the formatted conversation reaches the original 40,960-token limit. The failures are part of the result. No deleted history, invented arguments, longer model context, shortened response limit, exception-to-empty conversion or imposed score for a crash is used.

## Procedure and limits

1. Use [the original evaluator wrapper](evaluate.py) for every retained prediction. Keep completed rows and prereq files. [Checkpoint and hash](continuity.py) the existing response records before resumption. Restart through the same wrapper while new work completes.
2. When resumption stalls on a recognized failure, identify the blocked job through [a separate disposable replay](observe_failure.py). A [second diagnostic](window.py) can identify several failed independent jobs in one ready window of at most sixteen. Its exception handling is confined to the disposable replay. Even if other jobs in that replay finish, none of their answers enter the evaluation.
3. A [fresh temporary mirror](deferred.py) copies existing results, run metadata and memory state. Its resume ledger can contain the exact ID and traceback of an observed exception, **without a result**, for an independent multi-turn task only. The same original script is then invoked again. Temporary mirrors are never scored. Their contents are never counted as complete runs. The [mixed driver](mixed.py) can schedule a new isolated observation after a zero-progress failure or after two consecutive failed launches with no additional independent completions, even if unrelated memory work continues. This changes restart scheduling only. No memory prerequisite or descendant may be deferred.
4. The [handoff audit](handoff.py) matches the locked checkpoint, runner files, every emitted ID in every original invocation, the exact set of added rows and the hashes of all earlier records. It preserves memory snapshots, backs up the previous origin and imports only successfully emitted, traceback-free rows. [Console parsing](completion.py) tolerates interleaved thread headers in a DONE line. It checks the two counters and requires a literal completion ID. The ID must independently match a stored row. No missing completion is imputed. This was needed when a strict whitespace expression missed four DONEs and included a worker prefix in a fifth ID on one original-model queue.
5. [Retry unresolved tasks](final_dialog.py) at the original location with **no exception records**. If the driver stalls again, report it. Full scoring requires success of the real launcher and exact coverage. [Complete-category analysis](covered.py) is a separate diagnostic with the same upstream checker and complete ID sets, including prerequisites. Categories missing even one row are omitted entirely. Never use this analysis to compute a full BFCL score.

Even with greedy decoding, the batch neighbors and padding can change on restart. The numerical effect of this and asynchronous scheduling is not controlled. Treat partial coverage and runner exceptions as material limitations. No coverage or score from this process may be used to tune a model.

## Commands

These commands describe recovery in a separate copy with the original names and single-turn generation already complete. Keep only one driver attached to each job. Set `NAME` to `base` or `edited`. Use `--fresh` once only if no dialogue invocation exists. Read the new queue name from each log. The numeric suffix is the cumulative number of pending exceptions, which can increase by more than one.

```bash
PY=.venv/bin/python
NAME=base
"$PY" -m wsp.recover "$NAME" --fresh --more 2
```

Use one of the following drivers when a failed run reports a stalled temporary queue. Set `QUEUE` to its name. These are alternatives, each with a finite bound on additional isolated observations.

```bash
"$PY" -m wsp.window_chain "$QUEUE" --more 2
"$PY" -m wsp.mixed "$QUEUE" --check
"$PY" -m wsp.mixed "$QUEUE" --more 15
```

After a **successful temporary** run, set `QUEUE` to that run. Both handoff invocations check the full provenance. Only the second imports anything. A zero-progress failure in the final command exits with status 2.

```bash
"$PY" -m wsp.handoff "$QUEUE"
"$PY" -m wsp.handoff "$QUEUE" --commit
"$PY" -m wsp.final_dialog "$NAME"
```

After complete original runs, use the normal full scorer as shown in [REPRODUCE.md](REPRODUCE.md). When full scoring is blocked after retries in both origins, check only complete categories separately.

```bash
"$PY" -m wsp.covered base edited --score-complete --record
"$PY" -m unittest wsp.test_recovery wsp.test_mixed wsp.test_covered
```

The later MI study mirrors these utilities in a separate scratch tree and restricts them to its own checkpoint. The [MI driver](../miwsp/mirror_dialog.py) checks the source digests against the MI lock.


## Did every outstanding worker actually fail?

A single exception at the origin can hide other workers' progress. After the final retry stalls, [residuals.py](residuals.py) accounts for the remaining independent jobs separately. The only input to scheduling is whether an invocation raised an eligible exception. A disposable copy can record the exception type for each worker. Its replies are always discarded. The report checks each sidecar hash, the launcher hash and the pending ID set. It also checks that the original result hashes are unchanged. The count of observed exceptions in one replay says nothing about future batch schedules.

```bash
"$PY" -m wsp.residuals "$NAME"
"$PY" -m unittest wsp.test_residuals
```

If that window shows a possible completion, a fresh queue can use the unchanged original launcher. The queue suffix for this pass adds 1,000 per earlier handoff to avoid overwriting an old folder. Repeat the full handoff checks and the retry at the original location before computing coverage. No successful diagnostic reply, aborted row or temporary ledger is ever eligible for scoring. The MI mirror exposes this diagnostic as `miwsp.mirror_dialog recheck`.


## When another part of the job keeps making progress

[bounded.py](bounded.py) offers a separate scheduling option. Two consecutive failed invocations with fewer than sixteen independent completions each can repeatedly redo the same worker set. The original run showed this pattern even while unrelated memory work continued. Once this happens, or when a restart produces zero completions, the driver may ask for a fresh disposable window. The original exception must independently recur, have an eligible traceback and be attributable to a particular standalone worker before that worker is deferred. No inferences about individual outcomes or scores enter the decision. If an eligible exception cannot be established, the driver stops. The usual handoff, validation and origin retry requirements still apply.

```bash
"$PY" -m wsp.bounded "$QUEUE" --more 12
```

Use a fresh or failed origin only before any handoff, or a verified failed temporary queue. The MI mirror supports `miwsp.mirror_dialog bounded`. This option can change scheduling on restarts. The inference and scoring scripts, inputs, model, worker count, context limit and response limits are unchanged.

