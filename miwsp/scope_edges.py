"""Identify early routes into *incorrect* and correct T0 calls.

Enumerate the early weight edits and a joint final MLP group. The separate
T0 cursor assay decomposes the latter. Report all cases and the subset
where the prefill reproduces the original and edited natural call decision.
No score or response outside the synthetic development probes.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
import numpy as np
from .common import WORK, OUT, torch, digest, save, model_at, tensors
from .branches import Program, shapley
from .offtarget import measure
from .scope_cursor import TAG
from .echo_turn import BEGIN
from .summary import rows, get
from .free import fingerprint
from .suffix_screen import requests
from .weights import read


def assembly(m):
    ops = read(WORK / "plans" / TAG)
    groups = dict(condition=[], transmit=[], eligibility=[], name=[], last=[])
    for o in ops:
        k = (
            "last"
            if o.layer == 27
            else (
                "condition"
                if o.layer == 17 and o.op != "v"
                else (
                    "transmit"
                    if o.layer == 17
                    else "name" if o.layer == 21 else "eligibility"
                )
            )
        )
        groups[k].append(o)
    assert [len(p) for p in groups.values()] == [24, 1, 12, 4, 24]
    return Program(m, groups)


def summary(panel, tags, arms, truth):
    end = (1 << len(tags)) - 1
    base = arms["0"][:, 1] == BEGIN
    edited = arms[str(end)][:, 1] == BEGIN
    free = [rows(label, panel, "cuda") for label in ("base", TAG)]
    actual, after = [torch.tensor([x.first for x in batch]) for batch in free]
    ok_before, ok_after = [torch.tensor([x.ok for x in batch]) for batch in free]
    valid = (base == actual) & (edited == after)
    datasets = {
        "all": torch.ones_like(valid),
        "replayed": valid,
        "yes": truth,
        "no": ~truth,
        "over": after & ~truth,
        "under": ~after & truth,
        "added_bad": ~truth & ~actual & after,
        "added_good": truth & ~actual & after,
        "replayed_added_bad": ~truth & ~actual & after & valid,
        "replayed_added_good": truth & ~actual & after & valid,
        "strict_gain": ok_after & ~ok_before,
        "strict_loss": ok_before & ~ok_after,
        "bad_acceleration": after & ~actual & ok_before & ~ok_after,
    }
    if panel == "two_permissions":
        datasets.update(
            {"status_" + str(i): torch.arange(len(truth)) % 4 == i for i in range(4)}
        )
    gaps = np.stack([arms[str(k)][:, 0].double().numpy() for k in range(end + 1)])
    phi = shapley(gaps, len(tags))
    out = {}
    for k, yes in datasets.items():
        if not yes.any():
            continue
        stats = {}
        for label, v in arms.items():
            u = v[yes]
            stats[label] = dict(
                call=int((u[:, 1] == BEGIN).sum()),
                gap=float(u[:, 0].mean()),
                ok=int(((u[:, 1] == BEGIN) == truth[yes]).sum()),
            )
        by = {
            tag: dict(
                mean=float(v[yes.numpy()].mean()),
                positive=int((v[yes.numpy()] > 0).sum()),
                sufficient=stats[str(1 << i)]["call"],
                without=stats[str(end - (1 << i))]["call"],
            )
            for i, (tag, v) in enumerate(zip(tags, phi))
        }
        out[k] = dict(
            n=int(yes.sum()), replayed=int(valid[yes].sum()), by=by, stats=stats
        )
    return out


@torch.inference_mode()
def run(m, p, panels):
    old = fingerprint(m)
    for name in panels:
        samples, ids, want, token = requests(name)
        assert token == BEGIN
        with p.changed(p.all):
            assert (
                fingerprint(m)
                == get(OUT / f"free-cuda-{TAG}--{name}.json")["info"]["weights"]
            )
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        back = torch.tensor(order).argsort()
        vals = defaultdict(list)
        start = perf_counter()
        for i in range(0, len(order), 8):
            x = tensors([ids[j] for j in order[i : i + 8]], m.device)
            for k, r in p.fast_check(x, full=not i):
                vals[k].append(measure(r, BEGIN).cpu())
            if i % 96 == 0:
                print(name, i, len(order), round(perf_counter() - start, 2), flush=True)
        result = {k: torch.cat(z)[back] for k, z in vals.items()}
        stats = summary(name, p.tags, result, want)
        print(name, {k: v["n"] for k, v in stats.items()}, flush=True)
        assert fingerprint(m) == old
        save(
            OUT / f"scope-edges-{name}-{m.device.type}.json",
            dict(
                panel=name,
                order=p.tags,
                model=old,
                tag=TAG,
                recipe=digest(WORK / "plans" / TAG / "recipe.json"),
                ids=[u.uid for u in samples],
                summary=stats,
                values={k: z.tolist() for k, z in result.items()},
            ),
        )


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    ap = ArgumentParser()
    ap.add_argument(
        "panels", nargs="+", choices=["two_permissions", "veto", "follow", "goal"]
    )
    a = ap.parse_args()
    m = model_at(device="cuda")
    run(m, assembly(m), a.panels)
