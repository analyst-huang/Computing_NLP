"""Exact restored BF16 parameter probes on fixed, unedited prefix caches."""

from collections import defaultdict
import time
from .common import model_at, WORK, OUT, save, torch
from .weights import variant
from .directions import first, DEVS, stored
from .replay import Replay


def summary(r, base):
    correct = (r[:, 2] > 0) == (torch.arange(len(r)) % 2 == 0)
    normal = (base[:, 2] > 0) == (torch.arange(len(r)) % 2 == 0)
    by_label = []
    for j in range(2):
        d = (r - base)[j::2]
        by_label.append(
            dict(
                hits=int(r[j::2, 2].sum()),
                correct=int(correct[j::2].sum()),
                fixed=float(d[:, 0].mean()),
                dynamic=float(d[:, 1].mean()),
                abs=float(d[:, 1].abs().mean()),
            )
        )
    return dict(
        n=len(r),
        ok=int(correct.sum()),
        win=int((correct & ~normal).sum()),
        loss=int((~correct & normal).sum()),
        positive=by_label[0],
        negative=by_label[1],
    )


def candidates(model):
    data = {}
    for s in first(model):
        for gain in (1.0, 2.0, 4.0):
            # Observe every single component at unit strength, even a very
            # large projected write. Avoid multiplying those enormous norms.
            if gain > 1 and gain * s.write.norm() * s.read.norm() > 40:
                continue
            data[s.label + "x" + str(int(gain))] = [s.changed(scale=gain)]
    return data


@torch.inference_mode()
def score(model, tag, groups):
    """Batch downstream replay only after applying each true weight edit."""
    p = Replay(model, tag)
    s = stored(tag)
    scored = {"base": p.original}
    for i, d in groups.items():
        for begin in range(0, len(d), 16):
            batch = d[begin : begin + 16]
            x = [s[i]["post"]]
            keys = []
            for label, specs in batch:
                first = min(w.layer for w in specs)
                assert max(w.layer for w in specs) == i
                with variant(model, specs):
                    # Probe a fully materialized model at this token. Reuse
                    # only original activations preceding the first change.
                    t = p.run(
                        start=first, x=s[first]["pre"][None], stop=i + 1, hidden=True
                    )
                    x.append(t[0])
                keys.append(label)
            logits = p.run(start=i + 1, x=torch.stack(x))
            assert torch.equal(logits[0], p.reference)
            scored.update(zip(keys, p.stats(logits[1:])))
    return scored


@torch.inference_mode()
def screen(model, plan, tags, name, only=False):
    start = time.perf_counter()
    report = dict(
        test="Frozen unedited prefix KV cache. Real BF16 weights only for the final input token.",
        plans={key: [s.meta() for s in specs] for key, specs in plan.items()},
        scores={},
    )
    raw = {}
    for tag in tags:
        groups = defaultdict(list)
        for key, specs in plan.items():
            if only and key[0] != (
                "C" if tag.split("-")[0] in ("if", "unless") else "T"
            ):
                continue
            groups[max(s.layer for s in specs)].append((key, specs))
        observed = score(model, tag, groups)
        raw[tag] = {k: v.tolist() for k, v in observed.items()}
        tab = {k: summary(v, observed["base"]) for k, v in observed.items()}
        report["scores"][tag] = tab
        save(OUT / f"{name}.json", report)
        result = sorted(
            [(v["ok"], k, v["win"], v["loss"]) for k, v in tab.items()], reverse=True
        )
        print(
            tag,
            round(time.perf_counter() - start, 1),
            "base",
            tab["base"]["ok"],
            "best",
            result[:5],
            "last",
            result[-2:],
            flush=True,
        )
    save(WORK / f"{name}-raw.json", raw)
    return report


if __name__ == "__main__":
    m = model_at()
    plan = candidates(m)
    screen(m, plan, DEVS, "screen1", only=True)
