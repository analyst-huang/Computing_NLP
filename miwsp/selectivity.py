"""Which *other* positions are sensitive to removing an edit?

Unlike branches, include every fixed request, including stable outcomes.
Measure on the transcript of each model separately. Every counterfactual
gets exactly that transcript and the unchanged input, without further
decoding. In the primary ablation the omitted group uses original weights.
Compare with giving just that group to the original model.
"""

from argparse import ArgumentParser
from collections import defaultdict
import re
from time import perf_counter
import numpy as np
from .common import OUT, RELEASE, torch, save, model_at, tensors
from .free import cases, fingerprint
from .freeze import verify
from .branches import Program, responses
from .weights import read
from .release_program import configuration
from .summary import get
from .stimuli import resources
from .echo_turn import BEGIN, END
from wsp.probe import CLOSE

NAME = re.compile(r'"name"\s*:\s*"$')
ARGS = re.compile(r'"arguments"\s*:\s*$')
FIELD = re.compile(r'"arguments"\s*:\s*\{\s*"[^"]+"\s*:\s*"(?:[^"\\]|\\.)+$')


def points(tk, ids):
    """Emitted-token offsets. Never retokenize passages of a generated answer."""
    assert len(ids) > 0
    tag = tk.encode(CLOSE, add_special_tokens=False)
    assert len(tag) == 1
    ending = tag[0]
    yield "first", 0
    first = ids.index(BEGIN) if BEGIN in ids else len(ids) - 1
    if first > 0 and ids[first] in [BEGIN, END]:
        yield "after_text", first
        if first >= 4:
            yield "prose", first // 2
        # Additional period before the end of the prose. The last period
        # often coincides with after_text. Count each position only once.
        for k in range(1, first):
            piece = tk.decode(
                [ids[k - 1]],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if "." in piece:
                if not (first >= 4 and k == first // 2):
                    yield "after_period", k
                break
    if BEGIN not in ids:
        return
    # An unmatched earlier closing tag does not close this opening tag.
    last = ids.index(ending, first + 1) if ending in ids[first + 1 :] else len(ids)
    if last + 1 < len(ids):
        yield "after_tag", last + 1
    # Look for specific token boundaries in the first tool invocation.
    # E.g. an integer first argument can never supply this string-ID position.
    name = arguments = False
    for p in range(first + 1, last):
        a = tk.decode(
            ids[first + 1 : p],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if not name and NAME.search(a):
            yield "name", p
            name = True
        if name and not arguments and ARGS.search(a):
            arguments = True
            yield "argument_start", p
        if name and FIELD.search(a):
            token = tk.decode(
                [ids[p]], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            if token.startswith('"'):
                yield "after_value", p
                break


def prepare(panel, who, device):
    tk, fmt = resources()
    meta, ids = responses(who, panel, device)
    data = []
    for c, row, y in zip(cases(panel), meta, ids, strict=True):
        assert c.uid == row.uid
        x = tk.encode(c.prompt(fmt), add_special_tokens=False)
        landmarks = []
        for label, k in points(tk, y):
            landmarks.append(
                dict(
                    uid=c.uid,
                    role=label,
                    step=k,
                    token=y[k],
                    ok=row.ok,
                    family=c.family,
                    group=c.group,
                    required=row.required,
                )
            )
        assert len({z["step"] for z in landmarks}) == len(landmarks)
        data.append((x + y[:-1], len(x), landmarks))
    return sorted(data, key=lambda t: len(t[0]))


def compare(z, alt, labels):
    """Divergence from the unperturbed endpoint and displacement of emitted token."""
    i = torch.arange(len(labels), device=z.device)
    a = z.float().log_softmax(-1)
    b = alt.float().log_softmax(-1)
    kl = (a.exp() * (a - b)).sum(-1)
    s = b[i, labels] - a[i, labels]
    return torch.stack((z.argmax(-1).float(), alt.argmax(-1).float(), kl, s), 1).cpu()


def gather(prog, batch, modes, check=False):
    m = prog.model
    seq = tensors([r[0] for r in batch], m.device)
    ix = []
    offset = []
    ids = []
    for i, (x, width, selected) in enumerate(batch):
        for q in selected:
            ix.append(i)
            loc = width - 1 + q["step"] - len(x)
            assert -len(x) <= loc < 0
            offset.append(loc)
            ids.append(q["token"])
    target = torch.tensor(ids, device=m.device)
    i = torch.tensor(ix, device=m.device)
    j = torch.tensor(offset, device=m.device)
    ref = {}

    def receive(module, args, kwargs):
        assert kwargs.get("past_key_values") is None and not kwargs.get("use_cache")
        ref["x"] = args[0]
        ref["kw"] = kwargs

    h = m.model.layers[prog.start].register_forward_pre_hook(receive, with_kwargs=True)
    try:
        base = m.model(**seq, use_cache=False).last_hidden_state[i, j]
    finally:
        h.remove()

    def scores(mask):
        with prog.changed(mask):
            z = ref["x"]
            for b in m.model.layers[prog.start :]:
                z = b(z, **ref["kw"])
            x = m.model.norm(z)[i, j]
            if mask == 0:
                assert torch.equal(x, base)
            elif mask == prog.all and check:
                assert torch.equal(
                    x, m.model(**seq, use_cache=False).last_hidden_state[i, j]
                )
            return m.lm_head(x)

    a = scores(0)
    b = scores(prog.all)
    yield "all", compare(a, b, target)
    for bit, name in enumerate(prog.tags):
        if "alone" in modes:
            yield "alone_" + name, compare(a, scores(1 << bit), target)
        if "without" in modes:
            yield "without_" + name, compare(b, scores(prog.all ^ (1 << bit)), target)


def summarize(meta, values, who):
    n = len(meta)
    ids = np.array([t["token"] for t in meta])
    source = values["all"][:, 0 if who == "base" else 1].astype(int)
    replay = source == ids
    bins = defaultdict(list)
    for j, row in enumerate(meta):
        bins[row["role"]].append(j)
    assert n == sum(map(len, bins.values()))
    result = {}
    for k, indices in bins.items():
        m = replay[indices]
        scores = {}
        for key, r in values.items():
            first, second, kl, change = r[indices].T
            diff = first != second
            assert np.isfinite(r).all() and min(kl) > -1e-4
            scores[key] = dict(
                flips=int(diff.sum()),
                mean_kl=float(kl.mean()),
                p90_kl=float(np.quantile(kl, 0.9)),
                median_kl=float(np.median(kl)),
                positive=int((change > 0).sum()),
                support=float(change.mean()),
                absolute=float(abs(change).mean()),
                flips_on_replay=int((diff & m).sum()),
                removed_call=int(((first == BEGIN) & (second != BEGIN)).sum()),
                new_call=int(((first != BEGIN) & (second == BEGIN)).sum()),
                removed_end=int(((first == END) & (second != END)).sum()),
                new_end=int(((first != END) & (second == END)).sum()),
            )
        result[k] = dict(n=len(m), replayed=int(m.sum()), conditions=scores)
    return result


def measure(prog, data, who, modes, size=8):
    meta = []
    by = defaultdict(list)
    start = perf_counter()
    for j in range(0, len(data), size):
        batch = data[j : j + size]
        meta.extend(p for r in batch for p in r[2])
        for name, x in gather(prog, batch, modes, j == 0):
            by[name].append(x)
        if j % 128 == 0:
            print(who, j, len(data), round(perf_counter() - start, 1), flush=True)
    values = {k: torch.cat(v).double().numpy() for k, v in by.items()}
    assert len({(r["uid"], r["step"]) for r in meta}) == len(meta)
    return dict(
        path=who,
        n=len(data),
        batch=size,
        groups=prog.tags,
        modes=modes,
        summary=summarize(meta, values, who),
        order=["original", "intervened", "kl", "change_log_prob"],
        items=meta,
        scores={k: v.tolist() for k, v in values.items()},
    )


@torch.inference_mode()
def main():
    p = ArgumentParser()
    p.add_argument("panels", nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--names", nargs="+", choices=["base", "mi"], default=["base", "mi"])
    a = p.parse_args()
    verify()
    cfg = configuration()
    m = model_at(device=a.device)
    baseline = fingerprint(m)
    record = get(RELEASE / "compiled.json")
    assert baseline == record["original"]
    p = Program(m, {n: read(RELEASE / n) for n in cfg["components"]})
    with p.changed(p.all):
        assert fingerprint(m) == record["variants"]["mi"]["sha256"]
    for panel in a.panels:
        assert panel in cfg["confirmation"]["mi"]
        for who in a.names:
            data = prepare(panel, who, a.device)
            result = measure(p, data, who, ["alone", "without"])
            assert result["summary"]["first"]["n"] == len(data)
            path = OUT / f"selectivity-{a.device}-{who}-{panel}.json"
            if path.exists():
                assert get(path) == result
            else:
                save(path, result)
            assert fingerprint(m) == baseline
            print(
                panel,
                who,
                [(k, v["n"], v["replayed"]) for k, v in result["summary"].items()],
                flush=True,
            )
    verify()


if __name__ == "__main__":
    main()
