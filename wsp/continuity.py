"""Audit complete rows across natural restarts of the unmodified dialogue runner.

This reads no task definitions, reference answers or prompt contents.
It does not drive the benchmark. Use --snapshot before an ordinary restart.
The snapshot is kept in scratch and excluded from all packages.
"""

import argparse
import csv
import hashlib
import json
import re
import shutil

from .evaluate import WORK, ROOT
from .completion import done as verified_done, events as phase_done

E = ROOT / "wsp/evidence"
PRIOR = WORK.parent / "checkpoints"


def tags(folder):
    seen = {}
    for path in sorted(folder.rglob("*_result.json")):
        if not path.name.startswith(("BFCL_v4_memory_", "BFCL_v4_multi_turn_")):
            continue
        for line in path.open():
            if not line.strip():
                continue
            item = json.loads(line)
            key = item["id"]
            assert key not in seen and "traceback" not in item
            seen[key] = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
    return seen


def digest(table):
    return hashlib.sha256(json.dumps(table, sort_keys=True).encode()).hexdigest()


def snapshot(name):
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("invalid run name")
    home = WORK / name
    result = home / "outputs/full/result"
    events = [json.loads(line) for line in (home / "events.jsonl").read_text().splitlines()]
    d = [r for r in events if r["phase"] == "dialog"]
    if not d or d[-1]["returncode"] == 0:
        raise ValueError("No unsuccessful dialogue invocation")
    current = tags(result)
    PRIOR.mkdir(exist_ok=True, parents=True)
    archive = PRIOR / f"{name}-before-resume-{len(current)}"
    if not archive.exists():
        shutil.copytree(result, archive)
    assert tags(archive) == current
    print(name, len(current), digest(current))


def check(name):
    home = WORK / name
    result = home / "outputs/full/result"
    current = tags(result)
    archive = {}
    for prior in sorted(PRIOR.glob(f"{name}-before-resume-*")):
        old = tags(prior)
        assert len(old) == int(prior.name.split("-")[-1])
        assert old.items() <= current.items(), "Already-saved rows changed"
        archive[prior.name] = dict(rows=len(old), matched=len(old), canonical_sha256=digest(old))
    events = [json.loads(line) for line in (home / "events.jsonl").read_text().splitlines()]
    calls = [r for r in events if r["phase"] == "dialog"]
    log = (home / "logs/dialog.log").read_text(errors="replace")
    done = verified_done(log)
    assert len(done) == len(set(k for a, b, k in done))
    logs = log.split("Traceback (most recent call last):")
    runs = []
    incomplete = set()
    for phase in logs:
        seen = {k for k in re.findall(r"ID: (.*?), Turn: \d+, Step: \d+", phase)}
        dones = phase_done(phase)
        complete = {uid.removeprefix("multi_turn_") for _, _, uid in dones}
        unfinished = seen - complete
        if len(runs) < len(logs) - 1:
            incomplete.update(unfinished)
        runs.append(
            dict(
                completed=len(dones),
                expected_remaining=int(dones[0][1]) if dones else None,
                steps_logged=len(re.findall(r"ID: (.*?), Turn: \d+, Step: \d+", phase)),
                unfinished_ids_logged=len(unfinished),
            )
        )
    good = bool(calls) and calls[-1]["returncode"] == 0
    received = set()
    handoffs = []
    receipt = home / "handoffs.jsonl"
    if receipt.exists():
        from .handoff import chain

        for item in map(json.loads, receipt.read_text().splitlines()):
            added = set()
            for stage, keys, info in chain(WORK / item["temporary_queue"], home):
                assert item["stages"][stage] == info
                assert not added.intersection(keys)
                added.update(keys)
                trace = (WORK / stage / "logs/dialog.log").read_text(errors="replace")
                for chunk in trace.split("Traceback (most recent call last):")[:-1]:
                    seen = set(re.findall(r"ID: (.*?), Turn: \d+, Step: \d+", chunk))
                    finished = {
                        k.removeprefix("multi_turn_")
                        for _, _, k in phase_done(chunk)
                    }
                    incomplete.update(seen - finished)
            assert len(added) == item["new_rows"]
            assert added <= current.keys() and not added.intersection(received)
            assert digest({k: current[k] for k in added}) == item["new_rows_sha256"]
            assert not added.intersection(item["pending"])
            incomplete.update(k.removeprefix("multi_turn_") for k in item["pending"])
            received.update(added)
            handoffs.append(item)
    assert not received.intersection(k for _, _, k in done)
    if good:
        assert len(done) + len(received) == len(current) == 1376
        assert set(current) == {k for _, _, k in done} | received
        prior = 0
        for j, stage in enumerate(runs):
            prior += sum(r["new_rows"] for r in handoffs if r["invocations_before"] == j)
            if stage["completed"]:
                assert stage["expected_remaining"] == len(current) - prior
            prior += stage["completed"]
    record = dict(
        tag=name,
        complete=good,
        dialogue_invocations_finished=len(calls),
        failures=sum(e["returncode"] != 0 for e in calls),
        formatter_missing_arguments=log.count("KeyError: 'arguments'"),
        snapshots=archive,
        log_segments=runs,
        distinct_complete_rows=len(current),
        successful_ids_in_log=len(done),
        successful_ids_in_other_verified_queues=len(received),
        resumed_work=handoffs,
        incomplete_ids_logged=len(incomplete),
        final_rows_sha256=digest(current),
    )
    return record, incomplete


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot")
    p.add_argument("--base", default="base")
    p.add_argument("--edit", default="edited")
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    if args.snapshot:
        snapshot(args.snapshot)
        return
    reports = {}
    at_risk = set()
    for name in (args.base, args.edit):
        if not (WORK / name / "logs/dialog.log").exists():
            continue
        row, risk = check(name)
        at_risk.update(risk)
        reports[name] = row
        print(
            name,
            row["complete"],
            row["distinct_complete_rows"],
            row["failures"],
            len(row["snapshots"]),
            row["log_segments"][-1],
        )
    if not args.record:
        return
    if len(reports) != 2 or not all(r["complete"] for r in reports.values()):
        raise ValueError("Incomplete dialogue comparison")
    with (E / f"bfcl-full-{args.base}-vs-{args.edit}.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["group"] != "single"]
    summary = {}
    for group in ("multi", "memory"):
        current = [r for r in rows if r["group"] == group]
        flagged = [r for r in current if r["id"].removeprefix("multi_turn_") in at_risk]
        unaffected = [r for r in current if r["id"].removeprefix("multi_turn_") not in at_risk]

        def count(items):
            return dict(
                n=len(items),
                base=sum(int(r["base"]) for r in items),
                edited=sum(int(r["edit"]) for r in items),
            )

        summary[group] = dict(
            all=count(current),
            logged_unfinished_once_or_more=count(flagged),
            other=count(unaffected),
        )
    output = dict(
        note="Runs used the unmodified runner's resume mode. Log buffering can hide unfinished IDs. All later batch groupings can change. Memory tests can depend on previously unfinished prerequisite calls. The split is only a sensitivity check.",
        runs=reports,
        outcomes=summary,
    )
    path = E / f"resume-{args.base}-vs-{args.edit}.json"
    path.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
