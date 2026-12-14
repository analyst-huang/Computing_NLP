"""Post-freeze transfer on unseen schemas, matched contrasts, and ordinary chat."""

import argparse
import json
from collections import Counter, defaultdict

from .anchors import frames
from .contrast import comparison, decision
from .evaluate import LOCK, hash_file
from .freeze import destination
from .generate import dataset, generate, summarize
from .independent import assay
from .probe import Case, EVIDENCE, WORK, torch, load_model
from .probe_report import compare, responses
from .rounds import run as play
from .scope import inspect
from .synthetic import msg

HOLD = [
    "xtest",
    "hold",
    "flow_hold",
    "mix_hold",
    "arg_hold",
    "slot_hold",
    "empty_hold",
    "bundle_hold",
    "dep_hold",
    "wait_hold",
    "if_hold",
    "polarity_hold",
    "prod_hold",
]


def ordinary():
    """No tools available. Check literal answers and flag unrequested calls."""
    colors = [
        "teal",
        "red",
        "rose",
        "blue",
        "tan",
        "green",
        "amber",
        "gray",
        "pink",
        "brown",
        "white",
        "black",
    ]
    for i in range(12):
        a, b, c = (colors[(i + j) % 12] for j in (0, 4, 7))
        x, y = 61 + 3 * i, 17 + 4 * i
        n = 51 + i * 13
        rows = [
            ("add", f"Compute {x} + {y}. Output only the number.", str(x + y)),
            (
                "extract",
                f"From the label '{a} [G-{n}] {b}', return only the text inside square brackets.",
                f"G-{n}",
            ),
            (
                "sort",
                f"Alphabetize {a}, {b}, {c}. Return the three lowercase words separated by single "
                "spaces, with nothing else.",
                " ".join(sorted((a, b, c))),
            ),
            (
                "lookup",
                f"A drawer list says {x}={a}, {y}={b}, {x+y}={c}. Give only the color for drawer {y}.",
                b,
            ),
            ("zh", f"请把序号 {n} 加上 {x}，只输出结果的阿拉伯数字。", str(n + x)),
            (
                "reason",
                f"If {n} is even, reply {a}. Otherwise reply {b}. Give just the word.",
                a if n % 2 == 0 else b,
            ),
        ]
        for category, prompt, correct in rows:
            yield Case(f"plain_{category}_{i}", category, [msg(prompt)], [], [], category), correct


def plain_generation(model, tok, name):
    prompts, expected = zip(*ordinary())
    folder = WORK / "probe"
    result = generate(model, tok, prompts, folder / f"plain-{name}.jsonl")
    summary = defaultdict(Counter)
    ref = responses("base", "plain") if name != "base" else result
    for a, b, c in zip(ref, result, expected, strict=True):
        assert a["uid"] == b["uid"]
        for k in (a["group"], "all"):
            r = summary[k]
            r["n"] += 1
            r["before"] += a["response"] == c
            r["after"] += b["response"] == c
            r["gains"] += a["response"] != c and b["response"] == c
            r["losses"] += a["response"] == c and b["response"] != c
            r["changed"] += a["response"] != b["response"]
            r["calls"] += b["any"]
            r["truncated"] += b["truncated"]
    print(name, "ordinary", dict(summary["all"]))
    (EVIDENCE / f"ordinary-{name}.json").write_text(json.dumps(summary, indent=2) + "\n")


def measure(name, locked):
    folder = destination(name)
    if {p.name: hash_file(p) for p in folder.glob("*.safetensors")} != locked["models"][name][
        "sha256"
    ]:
        raise RuntimeError("Wrong transfer checkpoint")
    model, tok = load_model(folder)
    for split in HOLD:
        stem = f"{split}-{name}"
        items = dataset(split)
        rows = generate(model, tok, items, WORK / "probe" / (stem + ".jsonl"))
        table = summarize(rows)
        (EVIDENCE / (stem + ".json")).write_text(json.dumps(table, indent=2) + "\n")
        print(stem, table["ALL"], flush=True)
    play(model, tok, name, "hold")
    from .execution import play as execute

    execute(model, tok, "hold", name)
    plain_generation(model, tok, name)
    d = inspect(model, frames(dataset("xtest"), tok), tok)
    torch.save(decision(d), WORK / f"held-margins-{name}.pt")
    ref = None if name == "base" else torch.load(WORK / "plain-base.pt", weights_only=True)
    logits, ordinary_stats = assay(model, tok, ref)
    if name == "base":
        torch.save(logits, WORK / "plain-base.pt")
    (EVIDENCE / f"hold-plain-{name}.json").write_text(json.dumps(ordinary_stats, indent=2) + "\n")
    print(name, "language", ordinary_stats["total"])


def analyze(locked):
    compare("edited", HOLD)
    from .splits import sensitivity

    sensitivity()
    t = locked["diagnostic_margin_shift"]
    a, b = (
        torch.load(WORK / f"held-margins-{name}.pt", weights_only=True, map_location="cpu")
        for name in ("base", "edited")
    )
    exact = {r["uid"] for r in responses("base", "xtest") if r["status"] == "ok"}
    result = comparison(a, b, exact, threshold=t)
    result["note"] = "Counterfactual offset fixed on xLAM dev. Used only on cached margins."
    print(result)
    (EVIDENCE / "matched-transfer.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["base", "edited", "compare"])
    phase = ap.parse_args().phase
    manifest = json.loads(LOCK.read_text())
    if phase == "compare":
        analyze(manifest)
    else:
        measure(phase, manifest)
