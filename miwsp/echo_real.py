"""Read a proposed delayed-stop signal in previously generated sentences.

Only independent development samples. Replay a natural first declarative
sentence with the unmodified question. Check how often the highest-scoring
token matches the stored continuation after re-encoding. No reference
answer is inserted. Include both necessary and spurious later calls.
"""

from argparse import ArgumentParser
import re, json
from time import perf_counter
from .common import WORK, OUT, model_at, tensors, digest, torch
from .free import fingerprint, cases, probe_path
from .stimuli import resources
from .echo_turn import END
from .echo_probe import TAG
from .offtarget import measure
from .weights import read, variant


def cut(tk, r):
    text = r["response"]
    a = text.split("<tool_call>")[0]
    found = re.search(r"[.](?:\n+)?", a)
    if not found or r["first"]:
        return None
    prefix = text[: found.end()]
    start = tk.encode(prefix, add_special_tokens=False)
    full = tk.encode(text, add_special_tokens=False)
    if full[: len(start)] != start:
        return None
    nxt = full[len(start)] if len(start) < len(full) else tk.eos_token_id
    return start, nxt


def inputs(panel, tag=TAG):
    tk, fmt = resources()
    path = probe_path(tag, panel, "cuda")
    info = json.loads((OUT / f"free-cuda-{tag}--{panel}.json").read_text())
    assert info["output_sha256"] == digest(path)
    raw = list(map(json.loads, path.read_text().splitlines()))
    rows = []
    for c, r in zip(cases(panel), raw, strict=True):
        assert c.uid == r["uid"]
        pair = cut(tk, r)
        if pair is None:
            continue
        start, nxt = pair
        ids = tk.encode(c.prompt(fmt), add_special_tokens=False) + start
        rows.append(
            (
                ids,
                dict(
                    uid=c.uid,
                    group=c.group,
                    expected=bool(c.calls),
                    call=r["any"],
                    status=r["status"],
                    nxt=nxt,
                    position=len(start),
                ),
            )
        )
    return sorted(rows, key=lambda r: len(r[0]))


def cache(panel, device):
    return WORK / f"echo-real-{TAG}-{panel}-{device}.pt"


def capture(m, panel):
    rows = inputs(panel)
    t = perf_counter()
    where = cache(panel, m.device.type)
    if where.exists():
        print("Already captured", panel, len(rows))
        assert torch.load(where, weights_only=True)["rows"] == [r[1] for r in rows]
        return
    ln = m.model.layers[27].post_attention_layernorm
    grp = 8
    data = []
    margin = []
    assert rows
    for j in range(0, len(rows), grp):
        seq = tensors([i for i, r in rows[j : j + grp]], m.device)

        def collect(mod, args):
            data.append(args[0][:, -1].cpu().contiguous())

        h = ln.register_forward_pre_hook(collect)
        try:
            z = m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
        finally:
            h.remove()
        margin.append(measure(z, END).cpu())
        if j % 64 == 0:
            print(panel, j, len(rows), round(perf_counter() - t, 2), flush=True)
    mx = torch.cat(margin)
    matched = sum(
        int(r["nxt"] == v) for (_, r), v in zip(rows, mx[:, 1].tolist(), strict=True)
    )
    print(
        panel, len(rows), matched, "mean", round(float(mx[:, 0].mean()), 3), flush=True
    )
    torch.save(
        dict(mid=torch.cat(data), score=mx, rows=[r for i, r in rows]),
        where.with_suffix(".tmp"),
    )
    where.with_suffix(".tmp").replace(where)


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    m = model_at(device=a.device)
    old = fingerprint(m)
    with variant(m, read(WORK / "plans" / TAG)):
        for panel in a.panels:
            capture(m, panel)
    assert fingerprint(m) == old


if __name__ == "__main__":
    main()
