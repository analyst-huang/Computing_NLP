"""Separate lost native function from activity of new MLP programs.

Silence exactly the edited cells at the input to down_proj, at all
positions. Starting from the new and the old rows must give the very
same silenced predictions. Compare original -> silent -> installed, both
in isolation and in the presence of the remaining physical program.
This lesion does not create an edited checkpoint or a new candidate.
"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
import json
from .ordinary_effects import NAMES, SIZES, loaded, contrast
from .common import OUT, WORK, RELEASE, torch, model_at, digest, save
from .weights import read
from .fluency import logits, resources
from .free import fingerprint
from wsp.probe import PREFIX


def addresses(plan):
    by = {}
    for key, size in zip(NAMES, SIZES, strict=True):
        ops, plan = plan[:size], plan[size:]
        if not all(t.op in ("gate", "up", "down") for t in ops):
            continue
        cells = defaultdict(list)
        for o in ops:
            if o.op == "down":
                cells[o.layer].append(o.column)
        assert len(ops) == 3 * sum(map(len, cells.values()))
        by[key] = dict(cells)
    assert not plan
    return by


def frames(text):
    tk, fmt = resources()
    rows = []
    for kind, q, a in text:
        x = fmt._format_prompt([dict(role="user", content=q)], []) + PREFIX
        start = len(tk.encode(x, add_special_tokens=False))
        n = len(tk.encode(x + a + tk.eos_token, add_special_tokens=False)) - start
        rows.append(slice(-1 - n, -1))
    return rows


def measure(m, text, span, cells, silent=False, subset=None):
    traces = {}

    def install(layer, idx):
        def hook(mod, args):
            h = args[0]
            x = torch.cat([h[i, s] for i, s in enumerate(span)])
            for j in idx:
                r = x[:, j].float()
                amp = float(mod.weight[:, j].float().norm())
                traces[f"{layer}.{j}"] = dict(
                    activation=r.tolist(), norm=amp, write=(r.abs() * amp).tolist()
                )
            if silent:
                y = h.clone()
                for j in idx:
                    if subset is None or (layer, j) in subset:
                        y[..., j] = 0
                return (y,)

        return hook

    with ExitStack() as stack:
        for layer, indices in cells.items():
            down = m.model.layers[layer].mlp.down_proj
            stack.enter_context(down.register_forward_pre_hook(install(layer, indices)))
        z, t = logits(m, text)
    return z, traces


def shift(a, c, b, truth):
    removed = contrast(a, c, truth)
    added = contrast(c, b, truth)
    actual = contrast(a, b, truth)
    ix = actual["max_at"]
    values = {}
    old = a[ix].argmax()
    new = b[ix].argmax()
    for key, q in (("previous", a), ("silent", c), ("installed", b)):
        v = q[ix].float()
        values[key] = dict(top=int(v.argmax()), contrast=float(v[new] - v[old]))
    return dict(
        previous_silent=removed,
        silent_installed=added,
        previous_installed=actual,
        peak=values,
    )


@torch.inference_mode()
def run(m, confirm):
    if confirm:
        from .plain import PASSAGES

        source = OUT / "ordinary-effects-cuda-confirm.json"
        name = "mi"
        where = RELEASE / name
    else:
        from wsp.independent import PASSAGES

        source = OUT / "development-effects-cuda.json"
        name = "stage-joinlimit"
        where = WORK / "plans" / name
    info = json.loads(source.read_text())
    before = fingerprint(m)
    assert before == info["source"]
    reference = info["programs"][name]
    p, sha = loaded(m, name)
    assert sha == reference["weights"]
    coords = addresses(read(where))
    series = {}
    seq = frames(PASSAGES)
    base, truth = logits(m, PASSAGES)
    assert truth.tolist() == info["truth"]
    for key, cells in coords.items():
        bit = 1 << p.tags.index(key)
        table = {}
        for k, mask in [("alone", 0), ("other", p.all ^ bit)]:
            with p.changed(mask):
                prev, x = measure(m, PASSAGES, seq, cells)
                clear, _ = measure(m, PASSAGES, seq, cells, True)
            with p.changed(mask | bit):
                new, y = measure(m, PASSAGES, seq, cells)
                zero, _ = measure(m, PASSAGES, seq, cells, True)
                assert torch.equal(clear, zero)
            if not mask:
                assert torch.equal(prev, base)
                assert contrast(base, new, truth) == reference["results"]["only_" + key]
            else:
                assert (
                    contrast(base, prev, truth) == reference["results"]["remove_" + key]
                )
                assert contrast(base, new, truth) == reference["results"]["full"]
            z = shift(prev, clear, new, truth)
            z.update(native=x, replacement=y)
            if key == "advance":
                # Single-cell lesions for the two branches of this program.
                z["single_lesion"] = {}
                for l, group in cells.items():
                    for cell in group:
                        for state, s, value in (
                            ("original", mask, prev),
                            ("installed", mask | bit, new),
                        ):
                            with p.changed(s):
                                t, _ = measure(
                                    m, PASSAGES, seq, cells, True, {(l, cell)}
                                )
                            z["single_lesion"][state + "_" + str(cell)] = contrast(
                                value, t, truth
                            )
            print(
                key,
                k,
                *[
                    round(z[edge]["mean_kl"], 7)
                    for edge in (
                        "previous_silent",
                        "silent_installed",
                        "previous_installed",
                    )
                ],
                flush=True,
            )
            table[k] = z
        series[key] = table
    assert fingerprint(m) == before
    result = dict(source=digest(source), name=name, profile=series)
    suffix = "confirm" if confirm else "dev"
    file = OUT / f"word-units-{suffix}.json"
    if file.exists():
        assert result == json.loads(file.read_text())
    else:
        save(file, result)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args()
    if a.confirm:
        from .freeze import verify

        verify()
    else:
        assert not (OUT / "LOCK.json").exists()
    run(model_at(device="cuda"), a.confirm)
