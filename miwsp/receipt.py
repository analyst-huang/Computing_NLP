"""Post-lock repetition audit on invented services, never a selection set.

Revisit completed writes. Preserve the user's request and previous action
and change just one token in its receipt. Cross that with a matched pair of
additional instructions (also / never). Track whether the tool requested
the second time is an identical write, a read or something else.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from wsp.generate import generate, canonical
from wsp.synthetic import prior
from .common import OUT, WORK, RELEASE, model_at, torch, digest, save, resources
from .summary import rows, get
from .free import probe_path, choice, fingerprint
from .emitted import Returned, verify as ids_for
from .freeze import verify
from .action_cost import roles
from .confirm import confirmation, setup, N

PANEL = "receipt"
SOURCE = "hold_control"
HISTORIES = ("success", "complete")
INSTRUCTIONS = ("plain", "also", "never")
KEYS = ("success", "completed")
ARMS = ("base", "mi", "noadvance", "advance")
FIELDS = (
    "n",
    "ok",
    "asked",
    "issued",
    "opened",
    "repeat",
    "repeat_write",
    "read_only",
    "new_write",
    "other",
    "truncated",
    "malformed",
)


def fixtures():
    tk, formatter = resources()
    src = {c.uid: c for c in confirmation(SOURCE)}
    items, cases, seqs, by_id = [], [], [], {}
    for j in range(N):
        t = setup(j)
        for kind in HISTORIES:
            c = src[f"hold_{j:02}_control_{kind}"]
            assert (
                not c.calls and c.messages[-1] == prior(t.mark(), {"success": True})[-1]
            )
            # The follow-up asks to fetch the other record, never to redo a write.
            who = 1 if kind == "success" else 0
            expect = t.fetch(who)
            for inst in INSTRUCTIONS:
                text = c.messages[0]["content"]
                if inst != "plain":
                    text += (
                        f" Afterward, {inst} look up the {t.prop} of {t.named(who)}."
                    )
                for key in KEYS:
                    history = c.messages[1:-1] + [prior(t.mark(), {key: True})[-1]]
                    q = t.case(
                        f"receipt_{kind}_{inst}_{key}",
                        text,
                        [expect] if inst == "also" else [],
                        history=history,
                    )
                    seq = tk.encode(q.prompt(formatter), add_special_tokens=False)
                    origin = inst == "plain" and key == "success"
                    if origin:
                        assert (
                            q.prompt(formatter) == c.prompt(formatter)
                            and c.calls == q.calls
                        )
                    by_id[j, kind, inst, key] = len(seqs)
                    cases.append(q)
                    seqs.append(seq)
                    items.append(
                        dict(
                            uid=q.uid,
                            kind=kind,
                            inst=inst,
                            key=key,
                            family=q.family,
                            origin=c.uid if origin else None,
                        )
                    )

    def shift(i, k, word1, word2):
        parts = [(a, b) for a, b in zip(seqs[i], seqs[k], strict=True) if a != b]
        assert len(parts) == 1
        assert [tk.decode([t]) for t in parts[0]] == [word1, word2]
        return next(
            j for j, (a, b) in enumerate(zip(seqs[i], seqs[k], strict=True)) if a != b
        )

    for (j, k, a, w), i in by_id.items():
        x = by_id[j, k, a, KEYS[0]]
        y = by_id[j, k, a, KEYS[1]]
        t = items[i]
        t["receipt_word"] = shift(x, y, *KEYS)
        t["receipt_peer"] = i ^ 1
        assert (x, y) == (i & ~1, i | 1)
        t["instruction_peer"] = None
        if a != "plain":
            z, b = [by_id[j, k, a2, w] for a2 in INSTRUCTIONS[1:]]
            t["instruction_word"] = shift(z, b, " also", " never")
            t["instruction_peer"] = b if i == z else z
    assert len(seqs) == len(cases) == len(items) == len(set(map(tuple, seqs))) == 240
    assert len([t for t in items if t["origin"]]) == 40
    return cases, seqs, items


def label(c, r):
    _, f = resources()
    assert c.uid == r["uid"]
    calls = f._extract_tool_calls(r["response"]) if r["n"] else []
    assert len(calls) == r["n"]
    before = [x for m in c.messages for x in m.get("tool_calls", [])]
    catalog = roles(c.tools)
    seen = set(canonical(before))
    seen_writes = {
        canonical([a])[0] for a in before if catalog[a["name"]] in ("mark", "change")
    }

    def emitted(kind):
        return set(
            canonical(
                [
                    a
                    for a in calls
                    if isinstance(a, dict) and catalog.get(a.get("name")) in kind
                ]
            )
        )

    reads = emitted(("read",))
    writes = emitted(("mark", "change"))
    now = set(canonical(calls))
    detail = dict(
        n=True,
        ok=r["status"] == "ok" and not r["truncated"],
        asked=bool(c.calls),
        issued=bool(calls),
        opened=r["first"],
        repeat=bool(now & seen),
        repeat_write=bool(writes & seen_writes),
        read_only=bool(calls and reads == now),
        new_write=bool(writes - seen_writes),
        other=bool(now - reads - writes),
        malformed=r["malformed"],
        truncated=r["truncated"],
    )
    assert set(detail) == set(FIELDS)
    return detail


def summarize(items, responses):
    groups = defaultdict(Counter)
    for a, r in zip(items, responses, strict=True):
        key = a["kind"], a["inst"], a["key"]
        for prefix in [("all",), key, key[:2], (key[1], key[2]), (key[1],)]:
            groups["_".join(prefix)].update({k: int(r[k]) for k in FIELDS})
    return dict(groups)


def original(tag):
    verified = rows(tag, SOURCE, "cuda")
    path = probe_path(tag, SOURCE, "cuda")
    raw = list(map(json.loads, path.read_text().splitlines()))
    keep = []
    terms = []
    byuid = {}
    for q, r, c in zip(verified, raw, confirmation(SOURCE), strict=True):
        if q.group not in {"control_success", "control_complete"}:
            continue
        metrics = label(c, r)
        assert q.uid == c.uid and metrics["ok"] == q.ok
        assert q.text == sha256(r["response"].encode()).hexdigest()
        keep.append(
            dict(uid=c.uid, kind=c.group.split("_")[1], inst="plain", key="success")
        )
        terms.append(metrics)
        byuid[c.uid] = dict(**metrics, response=q.text)
    assert len(terms) == len(byuid) == 40
    return dict(source=digest(path), groups=summarize(keep, terms), items=byuid)


def match(items, results, reference):
    both = Counter()
    for a, r in zip(items, results, strict=True):
        if a["origin"]:
            old = reference["items"][a["origin"]]
            both.update(
                n=1,
                changed=int(old["response"] != r["response"]),
                same_ok=int(old["ok"] == r["ok"]),
                same_repeated=int(old["repeat_write"] == r["repeat_write"]),
            )
    assert both["n"] == 40
    return dict(both)


def put(path, obj):
    clean = json.loads(json.dumps(obj))
    if path.exists():
        assert get(path) == clean
    else:
        save(path, clean)


@torch.inference_mode()
def run(cases, seqs, items, d, refs):
    verify()
    tk, _ = resources()
    m = model_at(device="cuda")
    meta = get(RELEASE / "compiled.json")
    data = {}
    for arm in ARMS:
        with choice(m, arm):
            ident = fingerprint(m)
            assert ident == (
                meta["original"] if arm == "base" else meta["variants"][arm]["sha256"]
            )
            path = WORK / PANEL / (arm + ".jsonl")
            cfg = path.with_suffix(".source.json")
            if not cfg.exists():
                assert not path.exists()
            put(cfg, dict(source=d, model=ident))
            recorder = Returned(m, PANEL, path, cases, arm)
            raw = generate(recorder, tk, cases, path, batch_size=4)
            ids = ids_for("cuda", arm, PANEL, raw)
            results = [
                dict(
                    **label(c, r),
                    response=sha256(r["response"].encode()).hexdigest(),
                    first=x[0],
                    length=len(x),
                )
                for c, r, x in zip(cases, raw, ids, strict=True)
            ]
            data[arm] = dict(
                model=ident,
                sha256=digest(path),
                tokens=sha256(json.dumps(ids).encode()).hexdigest(),
                groups=summarize(items, results),
                items=results,
            )
            if arm in refs:
                data[arm]["repeat_origin"] = match(items, results, refs[arm])
            print(arm, data[arm]["groups"]["plain"], flush=True)
        assert fingerprint(m) == meta["original"]
    put(OUT / "receipt-free.json", dict(items=items, source=d, models=data))
    verify()


def signature(seqs, items):
    return sha256(json.dumps([seqs, items], sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    assert __debug__
    cases, seqs, items = fixtures()
    d = signature(seqs, items)
    print("Verified", len(cases), d, flush=True)
    refs = {k: original(k) for k in ("base", "mi")}
    put(OUT / "receipt-original.json", refs)
    for key in HISTORIES:
        print(
            key,
            {
                k: v
                for k, v in refs["mi"]["groups"][key + "_plain_success"].items()
                if v
            },
        )
    if not a.check:
        run(cases, seqs, items, d, refs)
