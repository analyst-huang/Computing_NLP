"""Post-lock paired arithmetic using only published, scored indicator columns.

No benchmark question, reply or answer text. Verify reports independently
against all paired rows. Link the two primary studies and quantify whether
the extra timing change is sufficient alone and effective in combination.
Never construct, select or load a checkpoint.
"""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from wsp import audit_results as prior
from wsp.paired import summarize

HERE = Path(__file__).resolve().parent
D = HERE / "evidence"
OLD = HERE.parent / "wsp/evidence"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(scope, before, after, store, history, index):
    stem = f"bfcl-{scope}-{before}-vs-{after}"
    folder = OLD if (before, after) == ("base", "edited") else D
    previous = prior.E
    try:
        prior.E = folder
        if folder == D:
            prior.same(
                prior.read(folder / (stem + ".json"))["protocol"],
                prior.read(OLD / "inference.json")[
                    "full" if scope == "single" else "subset"
                ],
            )
            # Run the independent checker without putting any files into
            # the locked directory. Resolve the shared protocol at its origin.
            prior.E = SharedProtocol(folder)
        info, rows = prior.check_one(stem, history)
    finally:
        prior.E = previous
    index[stem] = dict(
        **info,
        csv=digest(folder / (stem + ".csv")),
        report=digest(folder / (stem + ".json")),
    )
    assert len(rows) == len({r["id"] for r in rows})
    if store:
        assert set(store) == {r["id"] for r in rows}
    for r in rows:
        target = store.setdefault(
            r["id"], dict(category=r["category"], cluster=r["cluster"])
        )
        assert (target["category"], target["cluster"]) == (r["category"], r["cluster"])
        for key, who in (("base", before), ("edit", after)):
            obj = dict(
                score=int(r[key]),
                calls=int(r[key + "_calls"]),
                args=int(r[key + "_args"]),
                clean=r[key + "_parse"] in ("call", "text")
                and r[key + "_truncated"] != "True",
                truncated=r[key + "_truncated"] == "True",
                length=int(r[key + "_output_tokens"]),
                parse=r[key + "_parse"],
            )
            assert target.setdefault(who, obj) == obj
        target[f"{before}_{after}"] = dict(
            change=r["transition"], text=r["text_changed"] == "True"
        )


class SharedProtocol:
    def __init__(self, root):
        self.root = root

    def __truediv__(self, name):
        return (OLD if name == "inference.json" else self.root) / name


def cross(rows, x, y):
    def score(r, agent):
        return r[agent]["score"]

    table = [
        dict(
            category=r["category"],
            cluster=r["cluster"],
            base=score(r, x),
            edit=score(r, y),
        )
        for r in rows
    ]
    result = summarize(table)
    if x + "_" + y in rows[0] or y + "_" + x in rows[0]:
        signs = Counter()
        changes = Counter()
        for r in rows:
            sign = score(r, y) - score(r, x)
            v = r.get(x + "_" + y, r.get(y + "_" + x))
            if not v["text"]:
                assert sign == 0
            else:
                signs[{1: "rescued", -1: "lost", 0: "unchanged_score"}[sign]] += 1
            if sign:
                row = "gain" if sign == 1 else "loss"
                delta = r[y]["calls"] - r[x]["calls"]
                if delta:
                    desc = (
                        "begin"
                        if r[x]["calls"] == 0
                        else (
                            "abstain"
                            if r[y]["calls"] == 0
                            else "more" if delta > 0 else "fewer"
                        )
                    )
                else:
                    desc = "same_call_count" if r[x]["calls"] else "both_abstain"
                changes[f"{row}_{desc}"] += 1
        result["responded_differently"] = dict(signs)
        result["action_change"] = dict(changes)
    return result


def profile(rows, names, scope):
    comparisons = [("base", w) for w in names[1:]] + [("edited", "mi")]
    comparisons.extend([(w, "mi") for w in names if w not in ("base", "edited", "mi")])
    ans = dict(
        n=len(rows),
        order=names,
        correct={w: sum(r[w]["score"] for r in rows) for w in names},
        recognized_calls={w: sum(r[w]["calls"] for r in rows) for w in names},
        truncated={w: sum(r[w]["truncated"] for r in rows) for w in names},
    )
    ans["contrasts"] = {f"{x}_to_{y}": cross(rows, x, y) for x, y in comparisons}

    def pattern(keys):
        return dict(
            sorted(
                Counter("".join(str(r[w]["score"]) for w in keys) for r in rows).items()
            )
        )

    ans["patterns"] = pattern(names)
    ans["prior"] = pattern(["base", "edited", "mi"])
    if "notiming" in names:
        ans["with_timing"] = pattern(["base", "notiming", "mi"])
    if "timing" in names and "notiming" in names:
        c = Counter(
            r["mi"]["score"]
            - r["notiming"]["score"]
            - r["timing"]["score"]
            + r["base"]["score"]
            for r in rows
        )
        standalone = sum(r["timing"]["score"] - r["base"]["score"] for r in rows)
        on_other = sum(r["mi"]["score"] - r["notiming"]["score"] for r in rows)
        interaction = sum(k * n for k, n in c.items())
        assert on_other - standalone == interaction
        ans["timing_x_rest"] = dict(
            alone=standalone,
            conditional=on_other,
            interaction=interaction,
            distribution={str(k): v for k, v in sorted(c.items())},
            patterns=pattern(["base", "timing", "notiming", "mi"]),
        )
    return ans


def by_scope(scope, protocol, history, index, controls):
    names = ["base", "edited", "mi"]
    table = {}
    for pair in (("base", "edited"), ("base", "mi"), ("edited", "mi")):
        checked(scope, *pair, table, history, index)
    if controls:
        for name, scopes in protocol["diagnostic_bfcl"].items():
            if scope not in scopes:
                continue
            for tag in ("base", "mi"):
                checked(scope, tag, name, table, history, index)
            names.append(name)
    panels = {}
    for cat, test in (
        ("all", lambda s: True),
        ("AST", lambda s: not s.endswith("relevance")),
        ("irrelevant", lambda s: s.endswith("irrelevance")),
        ("live_relevance", lambda s: s == "live_relevance"),
        ("parallel", lambda s: "parallel" in s),
    ):
        use = [r for r in table.values() if test(r["category"])]
        if use:
            panels[cat] = profile(use, names, scope)
    return table, names, panels


def repeat(full, sub, names):
    assert sub.keys() <= full.keys()
    report = {}
    for name in names:
        a, b = [], []
        for key, v in sub.items():
            r = full[key]
            assert v["category"] == r["category"] and v["cluster"] == r["cluster"]
            a.append(r[name])
            b.append(v[name])
        report[name] = dict(
            n=len(a),
            score_changed=sum(x["score"] != y["score"] for x, y in zip(a, b)),
            any_stat_changed=sum(x != y for x, y in zip(a, b)),
            full=sum(x["score"] for x in a),
            subset=sum(y["score"] for y in b),
        )
    return report


def run(controls):
    cfg = prior.read(HERE / "chosen.json")
    lock = prior.read(D / "LOCK.json")
    assert digest(D / "LOCK.json") == (D / "LOCK.sha256").read_text().split()[0]
    assert digest(HERE / "chosen.json") == lock["files"]["miwsp/chosen.json"]
    assert digest(OLD / "LOCK.json") == lock["prior"]["wsp/evidence/LOCK.json"]
    for k, c in cfg["diagnostic_bfcl"].items():
        assert lock["models"][k]["scope"] == c
    history, index = {}, {}
    table, names, summary = {}, {}, {}
    for scope in ("single", "subset"):
        table[scope], names[scope], summary[scope] = by_scope(
            scope, cfg, history, index, controls
        )
        print(scope, summary[scope]["all"]["correct"], flush=True)
    overlap = repeat(table["single"], table["subset"], names["single"])
    return dict(
        source=digest(D / "LOCK.json"),
        controls=controls,
        files=index,
        groups=summary,
        overlap=overlap,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    a = ArgumentParser()
    a.add_argument("--controls", action="store_true")
    a.add_argument("--record", action="store_true")
    p = a.parse_args()
    report = run(p.controls)
    file = D / ("transfer-final.json" if p.controls else "transfer-primary.json")
    if file.exists():
        assert report == prior.read(file)
    elif p.record:
        file.write_text(json.dumps(report, indent=2) + "\n")
    print("Audit OK", len(report["files"]))
