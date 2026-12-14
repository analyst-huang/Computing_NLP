"""Separate issuing a call and picking a name given the opening syntax.

The same fixed string goes after the original prompt in each forward.
No tool name, argument, result, or user-specific continuation is supplied
as the response. Each of the three possible names starts distinctly.
Inspect only the invented development data where the next call is required.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json, time
from .common import model_at, OUT, WORK, save, digest, tensors, torch
from .stimuli import resources
from wsp.probe import OPEN
from .free import cases, probe_path, fingerprint
from .weights import read
from .suffix_screen import Stored, suffix
from .physical import input_at

START = OPEN + '\n{"name": "'


def fixtures(panel):
    assert panel in ("cube", "role", "conditional", "shift", "negate")
    tok, fmt = resources()
    tail = tok.encode(START, add_special_tokens=False)
    for c in cases(panel):
        if not c.calls:
            continue
        assert len(c.calls) == 1
        text = c.prompt(fmt)
        complete = tok.encode(text + START, add_special_tokens=False)
        assert complete == tok.encode(text, add_special_tokens=False) + tail
        names = [t["name"] for t in c.tools]
        assert len(names) == 3
        choices = {}
        for label in names:
            tokens = tok.encode(text + START + label, add_special_tokens=False)
            assert tokens[: len(complete)] == complete
            choices[label] = tokens[len(complete)]
        assert len(set(choices.values())) == 3
        yield c, complete, choices[c.calls[0]["name"]], choices, len(tail) + 1


def raw(panel, name):
    tk, fmt = resources()
    path = probe_path(name, panel, "cuda")
    stamp = json.loads((OUT / f"free-cuda-{name}--{panel}.json").read_text())
    assert stamp["output_sha256"] == digest(path)
    return {r["uid"]: r for r in map(json.loads, path.read_text().splitlines())}


def count(rows):
    out = defaultdict(list)
    for j, r in enumerate(rows):
        out["total"].append(r)
        out[r["group"]].append(r)
        out["free_" + r["status"]].append(r)
        if r["issued"]:
            out["issued"].append(r)
    result = {}
    for key, v in out.items():
        counts = {k: sum(w["probes"][k]["ok"] for w in v) for k in v[0]["probes"]}

        def score(arm):
            return sum(w["probes"][arm]["margin"] for w in v) / len(v)

        flips = Counter()
        for row in v:
            a = row["probes"]
            flips[str(int(a["base"]["ok"])) + str(int(a["all"]["ok"]))] += 1
        result[key] = dict(
            n=len(v),
            free_prefix=sum(r["issued"] for r in v),
            correct=counts,
            mean_margin={k: score(k) for k in counts},
            from_base_to_all=flips,
            matches_emitted_first_piece=sum(w["same"] for w in v),
        )
    return result


def run(m, name, panel):
    data = list(fixtures(panel))
    tk, fmt = resources()
    actual = raw(panel, name)
    a = Stored(m, name)
    b = m.model.layers[a.start]
    assert {r.layer for r in read(WORK / "plans" / name)} == {17}
    width = data[0][-1]
    assert {r[-1] for r in data} == {width}
    n = len(data)
    table = []
    t = time.perf_counter()
    for k in range(0, n, 8):
        group = data[k : k + 8]
        seq = tensors([v[1] for v in group], m.device)
        base, cache = input_at(m, seq, [b, b.mlp])
        assert torch.equal(base, suffix(m, 17, cache))
        answers = {"base": base}
        with a.active():
            current = suffix(m, 17, cache)
            answers["all"] = current
            if not k:
                assert torch.equal(
                    m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0], current
                )
            for spec in (
                "prompt",
                "decision",
                "syntax",
                "name",
                "pre",
                "except_decision",
                "restore",
            ):

                def block(mod, args, out):
                    old = cache[b.mlp]
                    # Position -width predicts the opening tag. Inputs after
                    # it are the common syntax. The final quote predicts name.
                    select = {
                        "prompt": slice(None, -width + 1),
                        "decision": slice(-width, -width + 1),
                        "syntax": slice(-width + 1, None),
                        "name": slice(-1, None),
                        "pre": slice(None, -width),
                        "except_decision": slice(-width, -width + 1),
                        "restore": slice(0, 0),
                    }[spec]
                    if spec == "except_decision":
                        r = out.clone()
                        r[:, select] = old[:, select]
                    else:
                        r = old.clone()
                        r[:, select] = out[:, select]
                    return r

                handle = b.mlp.register_forward_hook(block)
                try:
                    answers[spec] = suffix(m, 17, cache)
                finally:
                    handle.remove()
            assert torch.equal(answers.pop("restore"), base)
        val, top = torch.stack(list(answers.values())).float().topk(2, dim=2)
        ids = torch.stack(list(answers.values())).argmax(-1)
        for j, (c, seq, y, choices, _) in enumerate(group):
            metrics = {}
            for z, (label, logits) in enumerate(answers.items()):
                competitor = val[z, j, int(top[z, j, 0] == y)]
                index = int(ids[z, j])
                metrics[label] = dict(
                    ok=index == y,
                    top=index,
                    margin=float(logits[j, y] - competitor),
                    alternative=index in choices.values(),
                )
            record = actual[c.uid]
            issued = record["response"].startswith(START)
            same = False
            if issued:
                words = tk.encode(
                    c.prompt(fmt) + record["response"], add_special_tokens=False
                )
                if words[: len(seq)] == seq and len(words) > len(seq):
                    same = metrics["all"]["top"] == words[len(seq)]
            table.append(
                dict(
                    uid=c.uid,
                    group=c.group,
                    status=record["status"],
                    issued=issued,
                    same=same,
                    answer_token=y,
                    probes=metrics,
                )
            )
        if k % 64 == 0:
            print(panel, k, n, round(time.perf_counter() - t, 1), flush=True)
    return dict(
        n=n,
        model=name,
        stored=a.meta,
        syntax=START,
        width=width,
        base_restore=True,
        score=count(table),
        data=table,
    )


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+")
    ap.add_argument("--name", default="stage-fence")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        for panel in a.panels:
            print(panel, len(list(fixtures(panel))))
        return
    m = model_at(device="cuda")
    ref = fingerprint(m)
    for label in a.panels:
        r = run(m, a.name, label)
        assert fingerprint(m) == ref
        save(OUT / f"choice-{a.name}-{label}.json", r)
        print(label, r["score"]["total"], flush=True)


if __name__ == "__main__":
    main()
