"""Supplemental evaluation of *complete* dialogue categories in blocked runs.

Separate copies contain only original results with verified provenance,
never a single diagnostic, queue or placeholder. Require identical IDs and
checks to score_full.py within each category, including prerequisites. Use
the same scorer and arguments except that only covered categories are
listed. This procedure produces no benchmark-wide score.
"""

from argparse import ArgumentParser
from collections import Counter
from .completion import done as verified_done
from pathlib import Path
import json, os, re, shutil, sys, subprocess
from .benchmark import (
    MODEL,
    REPORTS,
    aggregate,
    categories,
    collect,
    contents,
    load_run,
)
from .continuity import check, digest, tags
from .deferred import RESULT, label, read, verify_runner
from .evaluate import LOCK, ROOT, WORK, hash_file


def coverage(expected, records):
    want = Counter(expected)
    assert want and all(v == 1 for v in want.values())
    seen = Counter()
    for row in records:
        if "traceback" in row or "result" not in row:
            raise ValueError("Invalid, failed or unresolved result")
        seen[row["id"]] += 1
    assert seen <= want, "Duplicate or foreign ID"

    def scored(ids):
        return sum("_prereq_" not in s for s in ids)

    return dict(
        complete=seen == want,
        rows=sum(seen.values()),
        expected=sum(want.values()),
        scored_rows=scored(seen),
        expected_scored=scored(want),
        pending=sum((want - seen).values()),
        manifest_sha256=digest(sorted(want)),
    )


def validate_origin(name):
    assert name in ("base", "edited")
    home = label(name)
    assert not (home / "pending.json").exists()
    meta = verify_runner(home)
    assert meta["sha256"] == read(LOCK)["models"][name]["sha256"]
    src = home / "outputs/full"
    config = read(src / "run_config.json")
    assert config == read(REPORTS / "inference.json")["full"]
    assert hash_file(src / "single_ids.json") == config["manifest_sha256"]
    state, _ = check(name)
    verified = tags(home / RESULT)
    completed = {
        uid
        for _, _, uid in verified_done(
            (home / "logs/dialog.log").read_text(errors="replace"),
        )
    }
    for item in state["resumed_work"]:
        from .handoff import chain

        for _, received, _ in chain(label(item["temporary_queue"]), home):
            assert not completed.intersection(received)
            completed.update(received)
    assert completed == verified.keys()
    if state["resumed_work"]:
        receipt = state["resumed_work"][-1]
        assert (
            state["dialogue_invocations_finished"] > receipt["invocations_before"]
        ), "Retry origin first"
    return src, state


def inspect(name, expected):
    src, state = validate_origin(name)
    paths = {}
    rows = {}
    for cat, want in expected.items():
        files = list((src / "result" / MODEL).rglob(f"BFCL_v4_{cat}_result.json"))
        assert len(files) <= 1
        if cat.startswith("memory_"):
            extra = list(
                (src / "result" / MODEL).rglob(f"BFCL_v4_{cat}_prereq_result.json")
            )
            assert len(extra) <= 1
            files.extend(extra)
        paths[cat] = files
        detail = coverage(want, (r for p in files for r in contents(p)))
        detail["files"] = {str(f.relative_to(src)): hash_file(f) for f in files}
        rows[cat] = detail
    assert sum(v["rows"] for v in rows.values()) == state["distinct_complete_rows"]
    assert sum(v["expected"] for v in rows.values()) == 1376
    return src, dict(continuity=state, coverage=rows)


def score(name, src, report):
    # Never overwrite a previous run. Keep source categories and score
    # records in their own roots. Only verified full category files enter.
    stats = report["coverage"]
    cs = [k for k, v in stats.items() if v["complete"]]
    tag = report["continuity"]["final_rows_sha256"][:16]
    dest = WORK.parent / "covered" / (name + "-" + tag)
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "success.json"
    for k in cs:
        for rel, h in stats[k]["files"].items():
            q = dest / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            if not q.exists():
                shutil.copyfile(src / rel, q)
            assert hash_file(q) == hash_file(src / rel) == h
    expected = {rel for k in cs for rel in stats[k]["files"]}
    assert {
        str(p.relative_to(dest)) for p in (dest / "result").rglob("*_result.json")
    } == expected
    cmd = [
        sys.executable,
        "-m",
        "bfcl_eval.eval_checker.eval_runner",
        "--model",
        "Qwen/Qwen3-1.7B-FC",
        "--test-category",
        *cs,
    ]
    invocation = dict(
        categories=cs, command=cmd, source=report["continuity"]["final_rows_sha256"]
    )
    if not cs:
        return dest
    if not receipt.exists():
        env = dict(
            os.environ,
            BFCL_PROJECT_ROOT=str(dest),
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        with (dest / "score.log").open("ab") as fp:
            subprocess.run(
                cmd,
                env=env,
                cwd=label(name),
                stdout=fp,
                stderr=subprocess.STDOUT,
                check=True,
            )
        receipt.write_text(json.dumps(invocation, indent=2) + "\n")
    assert read(receipt) == invocation
    report["invocation"] = invocation
    for k in cs:
        data, errors = load_run(dest, k)
        row = stats[k]
        assert len(data) == row["expected_scored"] == row["scored_rows"]
        row["correct"] = len(data) - len(errors)
        for rel, h in row["files"].items():
            assert hash_file(src / rel) == hash_file(dest / rel) == h
        (file,) = (dest / "score" / MODEL).rglob(f"BFCL_v4_{k}_score.json")
        row["score_sha256"] = hash_file(file)
        print(name, k, row["correct"], len(data), flush=True)
    return dest


def compare(roots, stats, groups):
    common = {
        g: [k for k in cats if all(stats[n]["coverage"][k]["complete"] for n in stats)]
        for g, cats in groups.items()
    }
    records = collect(roots["base"], roots["edited"], common, {})
    by_cat = {
        k: aggregate([r for r in records if r["category"] == k])
        for k in sum(common.values(), [])
    }
    by_group = {
        g: aggregate([r for r in records if r["group"] == g])
        for g, v in common.items()
        if v
    }
    full = [g for g, c in common.items() if len(c) == len(groups[g])]
    return dict(
        common=common,
        categories=by_cat,
        covered_groups_only=by_group,
        complete_families=full,
    )


def main():
    if not __debug__:
        raise RuntimeError("Assertions required.")
    p = ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", choices=("base", "edited"))
    p.add_argument("--score-complete", action="store_true")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    assert a.names in (["base"], ["edited"], ["base", "edited"])
    assert LOCK.exists()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        BFCL_PROJECT_ROOT=str(label(a.names[0]) / "outputs/full"),
    )
    from bfcl_eval.utils import load_dataset_entry

    groups = {k: v for k, v in categories().items() if k in ("multi", "memory")}
    # Same preflight as scripts/score_full.py. No prompts or reference outputs
    # are retained here. Only the scorer decides per-item correctness.
    expected = {
        k: [r["id"] for r in load_dataset_entry(k)] for k in sum(groups.values(), [])
    }
    table = {}
    roots = {}
    for name in a.names:
        src, r = inspect(name, expected)
        print(
            name,
            [
                (k, v["rows"], v["expected"], v["complete"])
                for k, v in r["coverage"].items()
            ],
            flush=True,
        )
        if a.score_complete:
            roots[name] = score(name, src, r)
        table[name] = r
    result = dict(
        restriction="Only categories with exact ID coverage, including prerequisites, no traceback, original runner. No partial rows scored.",
        lock=hash_file(LOCK),
        runs=table,
    )
    if a.score_complete and len(table) == 2:
        result.update(compare(roots, table, groups))
        for k, r in result["categories"].items():
            print(k, r["base"], r["edit"], r["n"], r["gains"], r["losses"])
    if a.record:
        assert a.score_complete
        path = REPORTS / ("covered-" + "-vs-".join(a.names) + ".json")
        if path.exists():
            assert read(path) == result
        else:
            path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
