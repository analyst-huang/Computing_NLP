"""Would the old model reproduce an unwanted call given its first token?

A *diagnostic only*. Feed actual observed tokens and the original batch
neighbors from MI replies. Verify every greedy step with the source. Repeat
the same fixed-prefix test under the other physical weights, including the
original model. No sampled or patched answer is used in a score.
"""

from argparse import ArgumentParser
from collections import defaultdict, Counter
import json
from hashlib import sha256
from transformers.cache_utils import DynamicCache
from wsp.probe import encode
from .branches import responses
from .common import OUT, WORK, RELEASE, model_at, torch, resources, digest
from .summary import get
from .emitted import verify as ids_for
from .freeze import verify
from .free import choice, fingerprint, probe_path
from .receipt import SOURCE, PANEL, fixtures, signature, put, label, HISTORIES
from .confirm import confirmation

ARMS = ["mi", "base", "noadvance", "advance"]


def original():
    raw = list(
        map(json.loads, probe_path("mi", SOURCE, "cuda").read_text().splitlines())
    )
    _, ids = responses("mi", SOURCE, "cuda")
    cases = confirmation(SOURCE)
    tags = []
    for c, r, x in zip(cases, raw, ids, strict=True):
        assert c.uid == r["uid"]
        tags.append(
            dict(uid=c.uid, group=c.group, first=x[0], **label(c, r))
            if c.group in {"control_" + k for k in HISTORIES}
            else None
        )
    assert sum(v is not None for v in tags) == 40
    return cases, ids, tags


def updated():
    cases, prompts, items = fixtures()
    meta = get(OUT / "receipt-free.json")
    assert meta["source"] == signature(prompts, items) and meta["items"] == items
    path = WORK / PANEL / "mi.jsonl"
    assert meta["models"]["mi"]["sha256"] == digest(path)
    raw = list(map(json.loads, path.read_text().splitlines()))
    ids = ids_for("cuda", "mi", PANEL, raw)
    assert (
        sha256(json.dumps(ids).encode()).hexdigest() == meta["models"]["mi"]["tokens"]
    )
    tags = []
    for a, r, x, case, q in zip(
        items, raw, ids, cases, meta["models"]["mi"]["items"], strict=True
    ):
        assert a["uid"] == r["uid"] == case.uid
        assert x[0] == q["first"] and len(x) == q["length"]
        assert all(q[k] == v for k, v in label(case, r).items())
        tags.append(dict(uid=a["uid"], group=a["inst"] + "_" + a["kind"], **q))
    return cases, ids, tags


def batches(name, device):
    cases, ids, groups = original() if name == SOURCE else updated()
    tk, fmt = resources()
    result = []
    for j in range(0, len(ids), 4):
        live = groups[j : j + 4]
        if not any(live):
            continue
        seq = encode(tk, [c.prompt(fmt) for c in cases[j : j + 4]], device)
        limit = max(len(x) for x, q in zip(ids[j : j + 4], live, strict=True) if q)
        pad = tk.pad_token_id
        assert pad != tk.eos_token_id
        record = torch.tensor(
            [x[:limit] + [pad] * max(limit - len(x), 0) for x in ids[j : j + 4]],
            device=device,
        )
        result.append((seq, record, live, [len(x) for x in ids[j : j + 4]]))
    return result


def replay(m, seq, record, tags, sizes, original):
    chosen = []
    pos = []
    x = seq.input_ids
    kw = dict(
        attention_mask=seq.attention_mask,
        use_cache=True,
        logits_to_keep=1,
        past_key_values=DynamicCache(config=m.config),
        cache_position=torch.arange(x.shape[1], device=m.device),
    )
    for k in range(record.shape[1]):
        inputs = m.prepare_inputs_for_generation(x, **kw)
        assert inputs["input_ids"].shape[1] == (1 if k else x.shape[1])
        out = m(**inputs, return_dict=True)
        z = out.logits[:, -1]
        chosen.append(z.argmax(-1))
        pos.append(z.float().log_softmax(-1).gather(1, record[:, k, None])[:, 0])
        if k + 1 < record.shape[1]:
            x = torch.cat([x, record[:, k : k + 1]], dim=1)
            kw = m._update_model_kwargs_for_generation(out, kw)
    guesses = torch.stack(chosen, 1).tolist()
    lp = torch.stack(pos, 1).tolist()
    results = {}
    for q, y, b, z, n in zip(tags, record.tolist(), guesses, lp, sizes, strict=True):
        if original:
            assert y[:n] == b[:n]
        if q is None:
            continue
        assert q["first"] == y[0] and n <= len(y)
        diff = [k for k in range(n) if b[k] != y[k]]
        results[q["uid"]] = dict(
            n=n,
            first=int(b[0]),
            different=diff,
            first_lp=z[0],
            subsequent_lp=sum(z[1:n]),
            body_mismatch=sum(0 < k < n - 1 for k in diff),
            end_mismatch=(n - 1) in diff,
        )
    return results


def report(tags, by_name):
    out = defaultdict(lambda: defaultdict(Counter))
    for q in tags:
        g = ["all", q["group"]]
        if q["repeat_write"]:
            g.append("repeat_write")
        if q["issued"] and not q["asked"]:
            g.append("unasked")
        if q["asked"] and q["ok"]:
            g.append("valid_required")
        for arm, data in by_name.items():
            r = data[q["uid"]]
            changes = r["different"]
            for key in g:
                out[key][arm].update(
                    n=1,
                    first_diff=int(0 in changes),
                    same_all=int(not changes),
                    same_after_first=int(not any(k > 0 for k in changes)),
                    lost_after_first=int(any(k > 0 for k in changes)),
                    only_first=int(changes == [0]),
                    same_body=int(r["body_mismatch"] == 0),
                    final_diff=int(r["end_mismatch"]),
                    total_tail=r["n"] - 1,
                    tail_diff=sum(k > 0 for k in changes),
                )
    return out


@torch.inference_mode()
def run():
    verify()
    meta = get(RELEASE / "compiled.json")
    m = model_at(device="cuda")
    origins = {}
    for panel in [SOURCE, PANEL]:
        data = batches(panel, m.device)
        tags = [t for _, _, v, _ in data for t in v if t]
        assert len(set(t["uid"] for t in tags)) == len(tags)
        table = {}
        for who in ARMS:
            with choice(m, who):
                assert fingerprint(m) == (
                    meta["original"]
                    if who == "base"
                    else meta["variants"][who]["sha256"]
                )
                current = {}
                for i, entry in enumerate(data):
                    current.update(replay(m, *entry, who == "mi"))
                    if (i + 1) % 16 == 0:
                        print(panel, who, i + 1, len(data), flush=True)
                assert len(current) == len(tags)
                table[who] = current
            assert fingerprint(m) == meta["original"]
        origins[panel] = dict(items=tags, decisions=table, groups=report(tags, table))
        print(panel, dict(origins[panel]["groups"]["repeat_write"]["base"]), flush=True)
    put(
        OUT / "repeat-suffix.json",
        dict(
            anchors=digest(OUT / "receipt-original.json"),
            receipt=digest(OUT / "receipt-free.json"),
            panels=origins,
        ),
    )
    verify()


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    assert __debug__
    if args.check:
        batch = batches(SOURCE, "cpu")
        print(len(batch), sum(v is not None for _, _, g, _ in batch for v in g))
    else:
        run()
