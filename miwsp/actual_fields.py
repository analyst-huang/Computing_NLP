"""Find optional-field boundaries in existing independent free development traces.

No reference prefixes are supplied to a model. Locate only delimiters at
which the original model could end a string-valued argument object. A
strict opportunity means closing *that one call* there would fix all the
remaining errors, if the other calls stayed fixed. A strict risk lies in
a completely correct response. Field order itself is not graded.
"""

from argparse import ArgumentParser
from collections import Counter
from time import perf_counter
import hashlib, json
from .common import model_at, WORK, OUT, tensors, save, torch, digest
from .free import probe_path, cases
from wsp.generate import canonical
from .fields import END_QUOTED, CONTINUE_QUOTED
from .stimuli import resources, CLOSE
from wsp.probe import OPEN


def sites(c, r, tk, fmt):
    # Only inspect generations with a reliable parsed array of call objects.
    if r["status"] not in ("ok", "args") or not c.calls or r["truncated"]:
        return
    text = r["response"]
    calls = fmt._extract_tool_calls(text)
    if not calls:
        return
    prompt = tk.encode(c.prompt(fmt), add_special_tokens=False)
    trace = tk.encode(text, add_special_tokens=False)
    op = tk.encode(OPEN, add_special_tokens=False)
    cl = tk.encode(CLOSE, add_special_tokens=False)
    assert len(op) == len(cl) == 1
    active = False
    current = -1
    needed = canonical(c.calls)
    for j, t in enumerate(trace):
        if t == op[0]:
            start = j + 1
            current += 1
            active = True
        elif t == cl[0]:
            active = False
        elif active and t in (END_QUOTED, CONTINUE_QUOTED):
            try:
                partial = json.loads(tk.decode(trace[start:j]) + '"}}')
            except ValueError:
                continue
            if not (
                isinstance(partial, dict)
                and set(partial) == {"name", "arguments"}
                and isinstance(partial["arguments"], dict)
            ):
                continue
            assert partial["name"] == calls[current]["name"]
            args = calls[current]["arguments"]
            if not all(
                k in args and args[k] == v for k, v in partial["arguments"].items()
            ):
                continue
            probe = calls.copy()
            probe[current] = partial
            if t == END_QUOTED:
                if partial != calls[current]:
                    continue
                group = "correct_end" if r["status"] == "ok" else "other_end"
            elif r["status"] == "ok":
                group = "must_continue"
            elif canonical(probe) == needed:
                group = "full_fix"
            elif canonical([partial])[0] in needed:
                group = "local_fix"
            else:
                group = "other_continue"
            yield group, t, prompt + trace[:j]


def data(name="base", device="cuda", panel="xdev"):
    assert panel in (
        "xdev",
        "fit",
        "paraphrase",
        "available",
        "binding",
        "fields",
        "field_pairs",
        "param",
    )
    tk, fmt = resources()
    raw = probe_path(name, panel, device)
    info = json.loads((OUT / f"free-{device}-{name}--{panel}.json").read_text())
    assert info["output_sha256"] == digest(raw)
    items = {c.uid: c for c in cases(panel)}
    traces = []
    for r in map(json.loads, raw.read_text().splitlines()):
        for k, t, history in sites(items[r["uid"]], r, tk, fmt):
            traces.append((r["uid"], k, t, history))
    return sorted(traces, key=lambda r: len(r[-1]))


def tracehash(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False).encode()).hexdigest()


@torch.inference_mode()
def collect(m, rows, panel):
    mid = []
    preds = []
    b = m.model.layers[27]

    def hook(mod, args):
        mid.append(args[0][:, -1].cpu().clone())

    h = b.post_attention_layernorm.register_forward_pre_hook(hook)
    try:
        t = perf_counter()
        for j in range(0, len(rows), 8):
            current = tensors([r[-1] for r in rows[j : j + 8]], m.device)
            logits = m(**current, use_cache=False, logits_to_keep=1).logits[:, 0]
            preds.append(logits.cpu())
            if j % 64 == 0:
                print(panel, j, len(rows), round(perf_counter() - t, 1), flush=True)
    finally:
        h.remove()
    x = torch.cat(mid)
    y = torch.cat(preds)
    assert len(x) == len(rows) == len(y)
    out = m.lm_head(
        m.model.norm(b.mlp(b.post_attention_layernorm(x.to(m.device))) + x.to(m.device))
    ).cpu()
    ref = y.argmax(-1)
    declared = torch.tensor([r[2] for r in rows])
    obs = dict(
        n=len(x),
        hash=tracehash(rows),
        model_device=m.device.type,
        greedy_matches=int((ref == declared).sum()),
        replay_exact=bool(torch.equal(y, out)),
        replay_top_equal=int((ref == out.argmax(-1)).sum()),
        by_group={},
    )
    for grp in sorted(set(r[1] for r in rows)):
        idx = [j for j, r in enumerate(rows) if r[1] == grp]
        mask = declared[idx] == ref[idx]
        obs["by_group"][grp] = dict(
            n=len(idx), matched=int(mask.sum()), cases=len({rows[k][0] for k in idx})
        )
    torch.save(
        {"mid": x, "reference": y, "hash": tracehash(rows)},
        WORK / f"actual-field-{panel}.pt",
    )
    save(OUT / f"actual-field-{panel}.json", obs)
    print(panel, obs, flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("panels", nargs="+")
    p.add_argument("--count", action="store_true")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    cache = {k: data(panel=k) for k in a.panels}
    for k, r in cache.items():
        print(k, len(r), Counter(z[1] for z in r), flush=True)
    if not a.count:
        m = model_at(device=a.device)
        for k, r in cache.items():
            collect(m, r, k)
