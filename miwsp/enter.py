"""Guard against misreading a negative argument instruction as a veto.

All the independent requests here require a call. Change a single token in
the request, which controls a field but ought not to affect launching it.
Compare the reader in the original model with the full installed cascade.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
import hashlib, json
from .common import OUT, WORK, save, digest, model_at, torch, tensors
from .stimuli import resources
from .fields import pairs, cases
from .offtarget import measure
from .echo_turn import BEGIN
from .free import fingerprint
from .physical import input_at
from .suffix_screen import Stored, suffix
from .role_trace import intervene

L = (16, 19)


def fixtures(split):
    a = [c for style in (0, 1) for c in pairs(split, style)] + list(cases(split))
    tk, h = resources()
    assert len(a) == 192 and all(len(c.calls) == 1 for c in a)
    ids = tk([c.prompt(h) for c in a], add_special_tokens=False).input_ids
    swaps = []
    for j in range(0, 96, 2):
        r, b = ids[j : j + 2]
        (diff,) = [i for i, (v, z) in enumerate(zip(r, b, strict=True)) if v != z]
        swaps.append((diff, r[diff], b[diff]))
        assert (
            len(a[j].calls[0]["arguments"]) == 1
            and len(a[j + 1].calls[0]["arguments"]) == 2
        )
    assert len(set((j, k) for i, j, k in swaps)) == 2
    return a, ids, swaps


def dest(split, device="cpu", tag="base"):
    return WORK / f"enter-{split}-{device}-{tag}.pt"


@torch.inference_mode()
def gather(m, split, tags, batch=8):
    a, ids, swaps = fixtures(split)
    states = {tag: defaultdict(list) for tag in ["base"] + tags}
    sites = {m.model.layers[l].post_attention_layernorm: l for l in L}
    pre = m.model.layers[L[0]]
    signature = fingerprint(m)
    variants = {k: Stored(m, k) for k in tags}
    for z in variants.values():
        assert z.start >= L[0]
    order = sorted(range(len(a)), key=lambda i: len(ids[i]))

    def record(tag, mod, y):
        states[tag]["x" + str(sites[mod])].append(y[:, -1].cpu().clone())

    start = perf_counter()
    for j in range(0, len(order), batch):
        seq = tensors([ids[t] for t in order[j : j + batch]], m.device)
        clean, ref = input_at(m, seq, [pre, *sites])
        for site in sites:
            record("base", site, ref[site])
        states["base"]["start"].append(measure(clean, BEGIN).cpu())
        for tag, obj in variants.items():

            def hook(mod, args, y):
                record(tag, mod, y)

            with obj.active():
                with intervene([(s, hook) for s in sites]):
                    z = suffix(m, L[0], ref)
                if not j:
                    assert torch.equal(
                        z, m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
                    )
                states[tag]["start"].append(measure(z, BEGIN).cpu())
        if j % 32 == 0:
            print(split, j, len(order), round(perf_counter() - start, 1), flush=True)
    assert fingerprint(m) == signature
    rev = torch.tensor(order).argsort()
    report = {}
    for tag, states_ in states.items():
        path = dest(split, m.device.type, tag)
        x = {k: torch.cat(v)[rev] for k, v in states_.items()}
        meta = dict(
            batch=batch,
            device=m.device.type,
            identifiers=[c.uid for c in a],
            groups=[c.group for c in a],
            swaps=swaps,
            prompt_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            original=signature,
            recipe=variants[tag].meta if tag in variants else {},
        )
        if path.exists():
            prior = torch.load(path, weights_only=True)
            assert meta == prior["meta"] and all(
                torch.equal(prior[k], v) for k, v in x.items()
            )
        else:
            torch.save(dict(meta=meta, **x), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        report[tag] = dict(
            sha256=digest(path),
            meta=meta,
            launched=int((x["start"][:, 1] == BEGIN).sum()),
        )
    save(OUT / f"enter-{split}-{m.device.type}.json", report)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--tags", nargs="*", default=[])
    p.add_argument(
        "--splits", nargs="+", choices=["source", "dev"], default=["source", "dev"]
    )
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    assert not (OUT / "LOCK.json").exists()
    m = model_at(device=a.device)
    for split in a.splits:
        gather(m, split, a.tags)
