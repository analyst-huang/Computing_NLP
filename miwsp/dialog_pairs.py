"""Read-only pairing of pre-audited, fully covered official dialogue categories.

If either side has a single absent row in a category, exclude that
entire category and show its coverage. Never turn this analysis into
a full score by rescaling available categories. The official scorer
decides individual outcomes outside this module.
"""

import json, os
from .bfcl import OLD, WRK, E, hash_file
from .freeze import verify
from wsp.benchmark import aggregate, categories, collect, only, MODEL, load_run
from wsp.continuity import digest, tags


def read(path):
    return json.loads(path.read_text())


def ready(folder, report, name):
    r = read(report)
    lock = folder / "evidence/LOCK.json"
    assert r["lock"] == hash_file(lock)
    state = r["runs"][name]
    src = folder / "work/bench" / name
    assert not (src / "pending.json").exists()
    manifest = read(src / "evidence.json")
    assert manifest["sha256"] == read(lock)["models"][name]["sha256"]
    assert manifest["scripts"] == read(lock)["scripts"]
    for k, val in manifest["scripts"].items():
        assert hash_file(src / "scripts" / (k + ".py")) == val
    results = src / "outputs/full"
    assert (
        read(results / "run_config.json")
        == read(OLD / "evidence/inference.json")["full"]
    )
    assert read(results / "run_config.json")["manifest_sha256"] == hash_file(
        results / "single_ids.json"
    )
    ref = state["continuity"]["final_rows_sha256"]
    assert digest(tags(results / "result")) == ref
    root = folder / "work/covered" / (name + "-" + ref[:16])
    for key, g in state["coverage"].items():
        if not g["complete"]:
            continue
        assert g["pending"] == 0
        for k, v in g["files"].items():
            assert hash_file(results / k) == v == hash_file(root / k)
        assert g["score_sha256"] == hash_file(
            only(root / "score" / MODEL, f"BFCL_v4_{key}_score.json")
        )
        x, f = load_run(root, key)
        assert len(x) == g["expected_scored"] == g["scored_rows"]
        assert len(x) - len(f) == g["correct"]
    return state["coverage"], root


def common(left, right, groups):
    assert left.keys() == right.keys() == set(sum(groups.values(), []))
    for k, w in left.items():
        z = right[k]
        for field in ("manifest_sha256", "expected", "expected_scored"):
            assert w[field] == z[field]
        assert w["complete"] == (w["pending"] == 0) and z["complete"] == (
            z["pending"] == 0
        )
    return {
        g: [k for k in keys if left[k]["complete"] and right[k]["complete"]]
        for g, keys in groups.items()
    }


def main():
    verify(True)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        BFCL_PROJECT_ROOT=str(WRK / "wsp/work/bench/mi/outputs/full"),
    )
    groups = {k: v for k, v in categories().items() if k in ("multi", "memory")}
    old = OLD / "evidence/covered-base-vs-edited.json"
    new = E / "covered-mi.json"
    m = WRK / "wsp"
    assert hash_file(new) == hash_file(m / "evidence/covered-mi.json")
    y, target = ready(m, new, "mi")
    for name in ("base", "edited"):
        x, ref = ready(OLD, old, name)
        same = common(x, y, groups)
        rows = collect(ref, target, same, {})
        results = {
            c: aggregate([p for p in rows if p["category"] == c])
            for c in sum(same.values(), [])
        }
        whole = {
            g: aggregate([p for p in rows if p["group"] == g])
            for g in groups
            if groups[g] == same[g]
        }
        for k, d in results.items():
            assert d["base"] == x[k]["correct"] and d["edit"] == y[k]["correct"]
            print(name, k, d["base"], d["edit"], d["n"], d["gains"], d["losses"])
        out = E / f"covered-{name}-vs-mi.json"
        data = dict(
            reference=name,
            comparison="mi",
            source=[hash_file(old), hash_file(new)],
            coverage={name: x, "mi": y},
            common=same,
            complete_groups_only=whole,
            categories=results,
        )
        if not out.exists():
            out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        assert read(out) == json.loads(json.dumps(data, allow_nan=False))
    verify(True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
