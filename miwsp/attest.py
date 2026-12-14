"""Independently reparse raw confirmation responses, histories and summary files.

No BFCL examples or new model predictions. Token transcripts for the complete
confirmation, including ordinary prompts and interactive sessions,
are verified against the decoded text, lengths and first-token fields.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib, json, math
from .common import OUT, WORK, RELEASE, digest, model_at, save, torch
from .freeze import LOCK, verify
from .confirm_run import PRIOR_MODEL, old_files, specs, PANELS, SUPPLEMENT
from .summary import compare, get, rows, sessions
from .free import cases, probe_path, fingerprint
from .sessions import advance, specification, identity, status
from .plain import SHORT
from .stimuli import resources
from .emitted import verify as decode
from .review import sample, report
from .registry import verify as verify_registry
from .release_program import configuration
from wsp.generate import diagnosis, CALL_ID


def conversion(obj):
    return json.loads(json.dumps(obj, allow_nan=False))


def raw_records(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def parse(case, row, ids=None):
    _, handler = resources()
    assert 0 < row["tokens"] <= 512 and (not row["truncated"] or row["tokens"] == 512)
    if ids is not None:
        assert row["first"] == (ids[0] == CALL_ID)
    assert row == diagnosis(
        case, row["response"], handler, row["tokens"], row["truncated"], row["first"]
    )
    return status(case, row)


def panel_record(device, name, panel, sha, ids=None):
    path = probe_path(name, panel, device)
    file = OUT / f"free-{device}-{name}--{panel}.json"
    info = get(file)
    assert info["info"]["weights"] == sha
    verified = rows(name, panel, device)
    raw = raw_records(path)
    if ids is None:
        ids = True
    if ids:
        returned = decode(device, name, panel, raw)
        assert (
            hashlib.sha256(json.dumps(returned).encode()).hexdigest()
            == info["tokens_sha256"]
        )
    else:
        returned = [None] * len(raw)
    for c, r, x, entry in zip(cases(panel), raw, returned, verified, strict=True):
        assert parse(c, r, x) == entry.state
    return dict(
        file=digest(file),
        n=len(raw),
        tokens=sum(r["tokens"] for r in raw),
        decoded=ids,
        ok=sum(r.ok for r in verified),
    )


def history(device, name, sha, split="new"):
    file = OUT / f"sessions-{device}-{name}--{split}.json"
    root = WORK / "session" / device / split / name
    doc = get(file)
    data = specification(split)
    _, handler = resources()
    n = len(data)
    assert (
        doc["tags"]
        == get(root / "run.json")
        == dict(
            model=sha,
            prompts=identity(data),
            n=n,
            dtype="torch.bfloat16",
            device=device,
            batch=4,
        )
    )
    checked = sessions(name, device, split)
    assert set(doc["sessions"]) == {s.uid for s in data} and len(checked) == n
    assert set(doc["files"]) == {k.name for k in root.glob("stage*.jsonl")}
    assert set(doc["returned"]) == set(doc["files"])
    finished = {}
    tally = defaultdict(Counter)
    nt = responses = 0
    for step in range(len(doc["files"])):
        path = root / f"stage{step}.jsonl"
        assert digest(path) == doc["files"][path.name]
        pending = []
        raw = raw_records(path)
        emitted = decode(device, name, "session-" + split + "-" + str(step), raw)
        assert (
            hashlib.sha256(json.dumps(emitted).encode()).hexdigest()
            == doc["returned"][path.name]
        )
        for s, r, seq in zip(data, raw, emitted, strict=True):
            record = doc["sessions"][s.uid]
            assert record["mode"] == s.mode and record["family"] == s.family
            c = s.current(step)
            label = parse(c, r, seq)
            assert record["trace"][step] == dict(
                id=c.uid,
                expected=len(c.calls),
                count=r["n"],
                tokens=r["tokens"],
                decision=r["first"],
                status=label,
                sha256=hashlib.sha256(r["response"].encode()).hexdigest(),
            )
            nt += r["tokens"]
            responses += 1
            end = advance(s, step, r, handler)
            if end is None:
                pending.append(s)
            else:
                assert end == record["result"] and len(record["trace"]) == step + 1
                finished[s.uid] = end
                for g in ("all", s.mode):
                    tally[g].update([end, "n"])
        data = pending
    assert not data and len(finished) == n and doc["tallies"] == tally
    return dict(
        file=digest(file), n=n, replies=responses, tokens=nt, ok=tally["all"]["ok"]
    )


def ordinary(device, name, sha):
    audit = panel_record(device, name, "plain", sha)
    file = OUT / f"ordinary-{device}-{name}.json"
    obj = get(file)
    gold = defaultdict(Counter)
    track = {}
    for c, r, (group, q, answer) in zip(
        cases("plain"),
        raw_records(probe_path(name, "plain", device)),
        SHORT,
        strict=True,
    ):
        state = status(c, r)
        ok = state == "ok" and r["response"].strip() == answer
        track[c.uid] = dict(response=r["response"], expected=answer, state=state, ok=ok)
        for g in ("all", group):
            gold[g].update(
                dict(n=1, ok=int(ok), tool=int(r["any"]), malformed=int(r["malformed"]))
            )
    assert gold == obj["exact"] and track == obj["checks"]
    before = get(OUT / f"ordinary-{device}-base.json")["continuations"]
    cont = obj["continuations"]
    assert cont["n"] == before["n"] > 0 and all(math.isfinite(v) for v in cont.values())
    assert 0 <= cont["changed"] <= cont["n"]
    if name == "base":
        assert all(
            cont[k] == 0
            for k in (
                "changed",
                "mean_kl",
                "max_kl",
                "mean_delta_nll",
                "mean_abs_delta_nll",
            )
        )
    audit.update(ordinary=digest(file), exact=gold["all"]["ok"])
    return audit


def pairs(device, cfg):
    hashes = {}

    def confirm(name, ref, keys, scope, interval):
        assert keys
        valid = compare(name, device, keys, ref, interval)
        ix = (
            "-".join(keys)
            if len(keys) < 4
            else hashlib.sha256(str(keys).encode()).hexdigest()[:12]
        )
        file = OUT / f"paired-{scope}-{device}-{ref}-{name}--{ix}.json"
        assert file.name not in hashes and get(file) == conversion(valid)
        hashes[file.name] = digest(file)

    for name, p in cfg.items():
        if name == "base":
            continue
        for ref in (("base", "primary") if name == "mi" else ("base",)):
            main = [k for k in PANELS if k in p]
            if main:
                confirm(name, ref, main, "confirm", True)
            if "new" in p:
                confirm(name, ref, ["new"], "confirm", True)
            for k in SUPPLEMENT:
                if k in p:
                    confirm(name, ref, [k], "additional", k.startswith("hold_"))
            if "xtest" in p:
                confirm(name, ref, ["xtest"], "reuse", False)
    return hashes


def audit(device, review=False):
    lock = verify(True)
    cfg = specs()
    assert lock["controls"] == cfg
    old_files()
    verify_registry(configuration()["development_mirror"])
    compiled = get(RELEASE / "compiled.json")
    sha = {n: d["sha256"] for n, d in compiled["variants"].items()}
    sha["base"] = compiled["original"]
    sha["primary"] = fingerprint(model_at(PRIOR_MODEL))
    result = {}
    for name, selected in cfg.items():
        assert len(selected) == len(set(selected))
        result[name] = {}
        for k in selected:
            if k == "new":
                out = history(device, name, sha[name])
            elif k == "ordinary":
                out = ordinary(device, name, sha[name])
            else:
                out = panel_record(device, name, k, sha[name])
            result[name][k] = out
        print(name, sum(r["n"] for r in result[name].values()), flush=True)
    summaries = pairs(device, cfg)
    record = dict(
        lock=digest(LOCK),
        device=device,
        sha256=sha,
        checks=result,
        comparisons=summaries,
    )
    if review:
        file = OUT / ("review-" + device + ".json")
        doc = get(file)
        cap = doc["per_panel_cap"]
        groups, samples = sample(device, cap)
        marks = {k: v["grade"] for k, v in doc["items"].items()}
        assert doc == conversion(report(groups, samples, marks, cap))
        record["review"] = digest(file)
    return record


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--review", action="store_true")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions")
    torch.set_num_threads(4)
    summary = audit(a.device, a.review)
    print("checked", len(summary["comparisons"]), "paired results")
    dest = OUT / ("attested-" + a.device + ".json")
    if dest.exists():
        assert get(dest) == summary
    elif a.record:
        assert a.review
        save(dest, summary)
