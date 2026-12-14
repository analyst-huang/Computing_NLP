"""Protect the earlier decision when the user vetoes an optional field.

A single-token contrast (Skip/Include, No/Yes) does not change call
eligibility. Constrain the two existing paired SiLU gates to be insensitive
to or suppressed on this contrast. Preserve the translation between gates,
up reads and down writes. All axes are from construction services.
"""

from functools import lru_cache
from collections import defaultdict
import json
from .common import OUT, torch, model_at, save, digest
from .enter import L, dest
from .geometry import spectrum, conditional, pairs
from .initial import outside
from .bounded import response, apply
from .consensus import definitions
from .early import vectors
from .refusal import options


@lru_cache(maxsize=8)
def data(split, layer, device="cpu", tag="base"):
    f = dest(split, device, tag)
    evidence = json.loads((OUT / f"enter-{split}-{device}.json").read_text())[tag]
    assert digest(f) == evidence["sha256"]
    src = torch.load(f, weights_only=True)
    assert json.loads(json.dumps(src["meta"])) == evidence["meta"]
    groups = defaultdict(list)
    for k, x in zip(src["meta"]["groups"], src["x" + str(layer)], strict=True):
        groups[k].append(x)
    assert len(groups) == 12
    return {k: torch.stack(v).float() for k, v in groups.items()}


def original(m, i):
    assert i in L
    if i == 16:
        return definitions(m, 16)["agree16dt80"], vectors(m, 16)["e"] * 4
    return definitions(m, 19)["agree19d0t60"], options(m, 19)["all"] * 6


def constraints(i, protect):
    yes, no = pairs(i)
    support = [z.mean(0) for z in yes + no] + list(outside(i))
    data_ = data("source", i)
    new = {k: z.mean(0) for k, z in data_.items()}
    simple = ["field0_end", "field1_end"]
    extended = ["other_unset", "other_ignore", "other_distractor"]
    if protect in ("ask", "question", "style", "control"):
        keep = ["field1_end", "field1_more"]
        q = ["field0_end", "field0_more"]
        if protect == "control":
            keep, q = q, keep
        against = (
            []
            if protect == "ask"
            else (
                q
                if protect in ("question", "control")
                else [k for k in new if k not in keep]
            )
        )
        return [new[k] for k in keep], support + [new[k] for k in against]
    if protect == "all":
        return list(new.values()), support
    if protect == "brief":
        return [new[k] for k in simple], support
    if protect == "other":
        return [new[k] for k in extended], support
    actual = simple if protect in ("literal", "pure") else simple + extended
    pos = [new[k] for k in actual]
    if protect == "pure":
        return pos, support + [new[k] for k in ("field0_more", "field1_more")]
    if protect == "wide":
        return pos, support
    return pos, support + [z for k, z in new.items() if k not in actual]


def fixes(i, g):
    spec = spectrum(i)
    y = {"zero": torch.zeros_like(g)}
    for kind in (
        "all",
        "brief",
        "pure",
        "literal",
        "shield",
        "wide",
        "other",
        "ask",
        "question",
        "style",
        "control",
    ):
        pos, protect = constraints(i, kind)
        p = torch.stack(pos).mean(0)
        q = conditional(p, protect + [z - p for z in pos[:-1]], spec, "soft512")
        assert (torch.stack(pos) @ q - 1).abs().max() < 1e-3
        assert (torch.stack(protect) @ q).abs().max() < 1e-3
        y[kind] = 6 * q
    states = data("source", i)
    pos, protect = constraints(i, "pure")
    diffs = [
        states[f"field{j}_end"].mean(0) - states[f"field{j}_more"].mean(0)
        for j in (0, 1)
    ]
    correct = []
    for j, d in enumerate(diffs):
        w = conditional(d, protect + [diffs[1 - j]], spec, "soft512")
        correct.append(w * (g @ d))
        y["equal" + str(j)] = correct[-1]
    y["equal"] = sum(correct)
    for j, d in enumerate(diffs):
        assert abs(float((g - y["equal"]) @ d)) < 1e-3
    y["inverse"] = -y["pure"]
    gen = torch.Generator().manual_seed(32633 + i)
    y["shuffled"] = y["pure"][torch.randperm(2048, generator=gen)]
    return y


@lru_cache(maxsize=1)
def plans(m):
    all_ = {}
    for i in L:
        (g, h, t), v = original(m, i)
        for k, z in fixes(i, g).items():
            for mul in (
                (1.0, 0.5, 1.5, 2.0, 3.0)
                if k
                in (
                    "pure",
                    "wide",
                    "shield",
                    "equal",
                    "all",
                    "brief",
                    "ask",
                    "question",
                    "style",
                    "control",
                )
                else (1.0,)
            ):
                tag = f"permit{i}{k}{round(mul*10)}"
                all_[tag] = apply(m, i, (g - mul * z, h - mul * z, t), v, tag)
    return all_


def instruments(m):
    report = {}
    for l in L:
        (g, h, t), _ = original(m, l)
        options_ = fixes(l, g)
        states = {}
        for split in ("source", "dev"):
            states.update({split + "_" + k: x for k, x in data(split, l).items()})
        from .initial import ELIG_DEV, OTHER
        from .directions import inputs

        for k, y in zip(
            ELIG_DEV + OTHER, inputs(l, "ln2", ELIG_DEV + OTHER), strict=True
        ):
            states[k + "_want"] = y[::2].float()
            states[k + "_no"] = y[1::2].float()
        rows = {}
        for k, x in states.items():
            control = {}
            for name, z in options_.items():
                v = response(x, (g - z, h - z, t))
                control[name] = dict(
                    norm=float(z.norm()),
                    projected=float((x @ z).mean()),
                    mean=float(v.mean()),
                    max=float(v.max()),
                    active=int((v > 0.3).sum()),
                )
            rows[k] = dict(
                n=len(x),
                gate=float((x @ g).mean()),
                where=float((x @ t).mean()),
                versions=control,
            )
        report[l] = rows
    return report


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    m = model_at()
    report = instruments(m)
    save(OUT / "enter-signals.json", report)
    for l, v in report.items():
        for k, r in v.items():
            if k.startswith("dev_field"):
                print(
                    l,
                    k,
                    round(r["gate"], 2),
                    [
                        round(r["versions"][s]["mean"], 3)
                        for s in ("zero", "pure", "equal", "wide")
                    ],
                )
