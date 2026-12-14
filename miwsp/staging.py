"""Compile exact CPU edits for development tests on another device."""

from argparse import ArgumentParser
import json
from .common import model_at, torch, WORK, OUT, save
from .free import program
from .weights import read, export


def compare(x, y):
    assert len(x) == len(y) > 0
    for a, b in zip(x, y):
        assert a.meta() == b.meta(), (a.meta(), b.meta())
        assert torch.equal(a.read, b.read), (
            a.label,
            "read",
            float((a.read - b.read).abs().max()),
        )
        assert torch.equal(a.write, b.write), (
            a.label,
            "write",
            float((a.write - b.write).abs().max()),
        )


def stage(m, label, recipe):
    assert label.startswith("stage-") and label[6:].replace("-", "").isalnum()
    folder = WORK / "plans" / label
    ops = program(m, recipe)
    if not folder.exists():
        export(folder, ops, recipe)
    else:
        assert json.loads((folder / "recipe.json").read_text())["description"] == recipe
    compare(ops, read(folder))
    return json.loads((folder / "recipe.json").read_text())


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("pair", nargs="+", help="label=program+program")
    args = ap.parse_args()
    m = model_at()
    for choice in args.pair:
        name, recipe = choice.split("=")
        label = "stage-" + name
        info = stage(m, label, recipe)
        save(OUT / (label + ".json"), info)
        print(
            name,
            recipe,
            len(info["operations"]),
            info["factors_sha256"][:12],
            flush=True,
        )
