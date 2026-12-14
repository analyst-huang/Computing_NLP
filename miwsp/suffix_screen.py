"""Full-sequence checks of preregisterable components on development data.

All tokens at and after the first changed block get the edited weights.
Cache only the prefix of *layers* that is identical for all variants.
Run a second whole-model forward for the first batch of every configuration
and verify every logit. No comparison here is a substitute for free decoding.
"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
import hashlib, json, time
from .common import torch, model_at, tensors, OUT, WORK, digest, save
from .free import cases, fingerprint
from .stimuli import resources
from .weights import read, patched
from .physical import input_at
from .offtarget import measure
from .fields import END_QUOTED, prefix as field_prefix
from .release_program import intervals

SUPPORTED = (
    "veto",
    "two_permissions",
    "op_start",
    "op_next",
    "enter_fields",
    "enter_field_pairs",
    "enter_param",
    "follow",
    "goal",
    "role",
    "param",
    "xdev",
    "fit",
    "binding",
    "available",
    "paraphrase",
    "catalog",
    "shift",
    "shift_sample",
    "extra",
    "negate",
    "if_dev",
    "polarity_dev",
    "prod_dev",
    "safe",
    "conditional",
    "cube",
    "fields",
    "field_pairs",
)


def requests(panel):
    assert panel in SUPPORTED
    tok, fmt = resources()
    a = cases(panel.removeprefix("enter_"))
    if panel in ("fields", "field_pairs", "param"):
        prompts = [c.prompt(fmt) + field_prefix(c) for c in a]
        positive = torch.tensor([len(c.calls[0]["arguments"]) == 1 for c in a])
        target = END_QUOTED
    else:
        prompts = [c.prompt(fmt) for c in a]
        positive = torch.tensor([bool(c.calls) for c in a])
        target = 151657
    ids = tok(prompts, add_special_tokens=False).input_ids
    return a, ids, positive, target


class Stored:
    """Store only the verified changed regions on device between calls."""

    def __init__(self, m, tag):
        assert tag.startswith("stage-") and tag[6:].replace("-", "").isalnum()
        p = WORK / "plans" / tag
        ops = read(p)
        self.start = min(k.layer for k in ops)
        self.meta = dict(start=self.start, recipe=digest(p / "recipe.json"))
        self.entries = []
        for target, bounds in intervals(ops).items():
            w = m.get_parameter(target)
            update = patched(w, target, ops).to(w)
            for box in bounds:
                self.entries.append((w[box], w[box].clone(), update[box].clone()))

    @contextmanager
    def active(self):
        try:
            for w, old, new in self.entries:
                w.copy_(new)
            yield
        finally:
            for w, old, new in self.entries:
                w.copy_(old)


def suffix(m, block, ref):
    x, kw = ref[m.model.layers[block]]
    for b in m.model.layers[block:]:
        x = b(x, **kw)
    return m.lm_head(m.model.norm(x)[:, -1:])[:, 0]


def report(examples, positive, delta, pred, target):
    r = defaultdict(list)
    for i, x in enumerate(examples):
        r["all"].append(i)
        r["yes" if positive[i] else "no"].append(i)
        r[x.group].append(i)
    current = pred[:, 1].eq(target)
    orig = delta[:, 1].eq(target)
    good = current == positive
    was = orig == positive
    return {
        k: dict(
            n=len(ids),
            yes=int(positive[ids].sum()),
            ok=int(good[ids].sum()),
            before=int(was[ids].sum()),
            win=int((good & ~was)[ids].sum()),
            loss=int((was & ~good)[ids].sum()),
            changes=int(pred[ids, 1].ne(delta[ids, 1]).sum()),
            mean=float(pred[ids, 0].mean()),
            effect=float((pred[ids, 0] - delta[ids, 0]).mean()),
            max_shift=float((pred[ids, 0] - delta[ids, 0]).abs().max()),
        )
        for k, ids in r.items()
    }


def validate_share(names, layer):
    """Require identical ordered edits below a shared layer."""
    from .staging import compare

    assert 0 < layer < 28
    ref = None
    for name in names:
        before = [p for p in read(WORK / "plans" / name) if p.layer < layer]
        assert before
        if ref is not None:
            compare(ref, before)
        ref = before


def evaluate(m, panel, options, quick=False, share=None):
    a, ids, positive, target = requests(panel)
    order = sorted(range(len(ids)), key=lambda j: len(ids[j]))
    if quick:
        order = order[:8]
    trace = hashlib.sha256(
        json.dumps([ids, positive.tolist(), target]).encode()
    ).hexdigest()
    states = defaultdict(list)
    layers = {s.start for s in options.values()}
    refs = {m.model.layers[i] for i in layers}
    widths = []
    start = time.perf_counter()
    for k in range(0, len(order), 8):
        indices = order[k : k + 8]
        x = tensors([ids[i] for i in indices], m.device)
        widths.append(x["input_ids"].shape[1])
        original, ref = input_at(m, x, refs)
        if not k:
            for j in layers:
                assert torch.equal(suffix(m, j, ref), original)
        states["base"].append(measure(original, target).cpu())
        if share:
            # Compute the common prefix a single time in the first installed
            # checkpoint. A direct full-model check is retained per variant.
            with next(iter(options.values())).active():
                anchor, shared = input_at(m, x, [m.model.layers[share]])
                assert torch.equal(anchor, suffix(m, share, shared))
        for key, v in options.items():
            with v.active():
                y = suffix(m, share, shared) if share else suffix(m, v.start, ref)
                if not k:
                    direct = m(**x, use_cache=False, logits_to_keep=1).logits[:, 0]
                    assert torch.equal(direct, y), (key, (direct != y).sum())
                states[key].append(measure(y, target).cpu())
        del ref
        if k % 128 == 0:
            print(
                panel, k, len(order), round(time.perf_counter() - start, 1), flush=True
            )
    a = [a[i] for i in order]
    t = {key: torch.cat(v) for key, v in states.items()}
    r = {key: report(a, positive[order], t["base"], v, target) for key, v in t.items()}
    print(
        panel,
        [(k, v["all"]["ok"], v["all"]["win"], v["all"]["loss"]) for k, v in r.items()],
        flush=True,
    )
    return dict(
        n=len(order),
        **({"shared_before": share} if share else {}),
        batch=8,
        widths=widths,
        device=m.device.type,
        inputs_sha256=trace,
        target=target,
        full_identity=len(widths) and len(order[:8]),
        arms={k: v.meta for k, v in options.items()},
        scores=r,
        order=order,
        actual={k: v.tolist() for k, v in t.items()},
    )


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+", choices=SUPPORTED)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--scope", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--shared-before", type=int)
    z = ap.parse_args()
    m = model_at(device=z.device)
    sha = fingerprint(m)
    options = {k: Stored(m, k) for k in z.names}
    if z.shared_before is not None:
        validate_share(options, z.shared_before)
    record = {}
    for panel in z.panels:
        data = evaluate(m, panel, options, z.quick, z.shared_before)
        assert fingerprint(m) == sha
        record[panel] = data
        if not z.quick:
            save(OUT / f"suffix-{z.device}-{z.scope}.json", record)


if __name__ == "__main__":
    main()
