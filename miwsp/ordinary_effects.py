"""Trace concentration of distribution changes outside the tool task.

Development uses inherited short passages, confirmation uses separate
texts sealed in plain.py. No BFCL prompts, no free replies or updates.
The two decompositions turn one part on by itself or revert it while
leaving every other part on. KL is always relative to the unedited model.
"""

from argparse import ArgumentParser
import hashlib, json
import torch
from .common import WORK, OUT, RELEASE, save, model_at
from .branches import Program
from .free import fingerprint
from .fluency import logits, compare, resources
from .weights import read
from wsp.probe import PREFIX

NAMES = (
    "condition",
    "transmit",
    "timing",
    "eligibility",
    "field",
    "name",
    "stop",
    "advance",
    "empty",
    "veto",
)
SIZES = (24, 1, 3, 12, 3, 4, 6, 6, 6, 6)


def loaded(m, label):
    if label == "mi":
        from .release_program import configuration

        groups = {k: read(RELEASE / k) for k in configuration()["components"]}
        assert list(groups) == list(NAMES)
        assert tuple(map(len, groups.values())) == SIZES
    else:
        plan = read(WORK / "plans" / label)
        assert len(plan) == sum(SIZES)
        groups = {}
        j = 0
        for k, l in zip(NAMES, SIZES, strict=True):
            groups[k] = plan[j : j + l]
            j += l
    p = Program(m, groups)
    with p.changed(p.all):
        sha = fingerprint(m)
    if label == "mi":
        assert (
            sha
            == json.loads((RELEASE / "compiled.json").read_text())["variants"]["mi"][
                "sha256"
            ]
        )
    else:
        assert (
            sha
            == json.loads((OUT / f"free-cuda-{label}--follow.json").read_text())[
                "info"
            ]["weights"]
        )
    return p, sha


def positions(passages, truth):
    tk, h = resources()
    tokens = []
    info = []
    for j, (label, q, a) in enumerate(passages):
        prefix = h._format_prompt([dict(role="user", content=q)], []) + PREFIX
        m = len(tk.encode(prefix, add_special_tokens=False))
        y = tk.encode(prefix + a + tk.eos_token, add_special_tokens=False)[m:]
        for i, target in enumerate(y):
            info.append(dict(passage=j, topic=label, position=i, final=i == len(y) - 1))
            tokens.append(target)
    assert truth.tolist() == tokens
    return info


def contrast(a, b, y):
    result = compare(a, b, y)
    divergence = []
    for i in range(0, len(y), 40):
        x = a[i : i + 40].float().log_softmax(1)
        v = b[i : i + 40].float().log_softmax(1)
        divergence.append((x.exp() * (x - v)).sum(1))
    kl = torch.cat(divergence)
    changed = b.argmax(1) != a.argmax(1)
    assert (
        result["max_kl"] == float(kl.max()) and int(changed.sum()) == result["changed"]
    )
    order = kl.argsort(descending=True)
    keep = torch.ones_like(changed)
    keep[order[:5]] = False
    result.update(
        max_at=int(order[0]),
        without_five=float(kl[keep].mean()),
        top_five_share=(
            float(kl[~keep].sum() / kl.sum()) if float(kl.sum()) > 0 else 0.0
        ),
        kl=kl.cpu().tolist(),
        changed_at=changed.nonzero().flatten().cpu().tolist(),
        predicted=b.argmax(1).cpu().tolist(),
    )
    return result


@torch.inference_mode()
def run(m, confirm):
    if confirm:
        from .plain import PASSAGES

        names = ["mi"]
    else:
        from wsp.independent import PASSAGES

        names = ["stage-joinlimit", "stage-bjoint", "stage-denysafe"]
    base = fingerprint(m)
    a, y = logits(m, PASSAGES)
    table = {}
    for label in names:
        p, sha = loaded(m, label)
        scores = {}
        masks = {"full": p.all}
        for j, key in enumerate(NAMES):
            masks["only_" + key] = 1 << j
            masks["remove_" + key] = p.all ^ (1 << j)
        for name, mask in masks.items():
            with p.changed(mask):
                b, t = logits(m, PASSAGES)
            assert torch.equal(y, t)
            scores[name] = contrast(a, b, y)
            print(
                label,
                name,
                round(scores[name]["mean_kl"], 7),
                scores[name]["changed"],
                scores[name]["max_at"],
                flush=True,
            )
            del b
        table[label] = dict(weights=sha, results=scores)
        del p
        assert fingerprint(m) == base
        if label == "mi":
            saved = json.loads((OUT / f"ordinary-{m.device.type}-mi.json").read_text())
            for key, val in saved["continuations"].items():
                assert val == scores["full"][key]
    info = dict(
        source=base,
        device=m.device.type,
        passages=hashlib.sha256(json.dumps(PASSAGES).encode()).hexdigest(),
        truth=y.cpu().tolist(),
        original=a.argmax(1).cpu().tolist(),
        positions=positions(PASSAGES, y),
        programs=table,
    )
    path = OUT / (
        f"ordinary-effects-{m.device.type}-confirm.json"
        if confirm
        else f"development-effects-{m.device.type}.json"
    )
    if path.exists():
        assert json.loads(path.read_text()) == info
    else:
        save(path, info)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.confirm:
        from .freeze import verify

        verify()
    else:
        assert not (OUT / "LOCK.json").exists()
    run(model_at(device=args.device), args.confirm)
