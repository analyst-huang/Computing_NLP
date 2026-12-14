"""Compare portable development factors with fresh construction.

Some components were produced in different CPU process contexts.
Measure both float32 displacement and BF16 entry count. Disallow
substitution of the slightly different one, even when argmax agrees.
"""

import json
from .common import WORK, OUT, save, torch, model_at
from .release_program import isolated, assemble
from .weights import read
from .staging import compare
from .free import fingerprint


def error(m, a, b):
    assert len(a) == len(b) > 0
    d = []
    for s, t in zip(a, b, strict=True):
        assert s.meta() == t.meta()
        x = m.get_parameter(s.target)[s.region].float()

        def apply(o):
            return (x + o.scale * torch.outer(o.write, o.read)).bfloat16()

        u = apply(s)
        v = apply(t)
        w = u.view(torch.int16) != v.view(torch.int16)
        d.append(
            dict(
                name=s.label,
                read=float((s.read - t.read).abs().max()),
                write=float((s.write - t.write).abs().max()),
                entries=int(w.sum()),
                amplitude=float((u.float() - v.float()).abs().max()),
            )
        )
    return d


def config():
    text = json.loads((WORK / "plans/stage-both36/recipe.json").read_text())[
        "description"
    ]
    z = text.split("+")
    components = dict(
        zip(
            (
                "condition",
                "transmit",
                "timing",
                "eligibility",
                "field",
                "name",
                "stop",
                "advance",
                "empty",
            ),
            z[:3] + ["+".join(z[3:5])] + z[5:],
            strict=True,
        )
    )
    return dict(seed=75226, components=components, compiler_threads=5)


@torch.inference_mode()
def run():
    assert not (OUT / "LOCK.json").exists()
    m = model_at()
    original = fingerprint(m)
    cfg = config()
    root = WORK / "plans"
    main = read(root / "stage-both36")
    arms = assemble(m, cfg)
    compare(arms["mi"][0], main)
    print("Nine parts reproduced", len(main), flush=True)
    result = {}
    for name, recipe in (
        ("denysafe", "postdenyguardedc"),
        ("secondend", "preservemultiallsoft512b"),
    ):
        reference = read(root / ("stage-" + name))
        compare(reference[:-6], main)
        result[name] = {}
        for t in (4, 5):
            tail = isolated(recipe, t)
            measured = error(m, tail, reference[-6:])
            if t == 4:
                compare(main + tail, reference)
            result[name][t] = measured
            print(name, t, sum(row["entries"] for row in measured), flush=True)
    assert fingerprint(m) == original
    save(
        OUT / "numerical-check.json",
        dict(baseline=original, arms=cfg, reproduced=len(main), report=result),
    )


if __name__ == "__main__":
    run()
