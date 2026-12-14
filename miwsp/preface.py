"""Post-hoc synthetic counterfactuals on tool name errors after an early call.

Keep the historical user and tool messages fixed. Use the unedited model's
own lead-in, omit it, or replace it. Feed no tool name or arguments. Four
short matched alternatives change one word. Compare predicted first pieces
under the original and installed weights. Run only as a diagnostic.
"""

from collections import Counter, defaultdict
from time import perf_counter
from argparse import ArgumentParser
from .common import model_at, OUT, WORK, torch, tensors, save
from .name_probe import raw, START, fixtures
from .weights import variant, read
from .stimuli import resources
from wsp.probe import OPEN
from .physical import input_at
from .suffix_screen import suffix
from .free import fingerprint

PANELS = ("cube", "shift", "conditional", "negate")
ACTIONS = ("check", "pin", "change", "describe")


def entries():
    tok, fmt = resources()
    for panel in PANELS:
        old = raw(panel, "base")
        after = raw(panel, "stage-fence")
        for c, seq, y, choices, _ in fixtures(panel):
            a, b = old[c.uid], after[c.uid]
            first, sep, rest = a["response"].partition(OPEN)
            if not sep or not first.strip():
                continue
            parts = {"empty": "", "actual": first, "neutral": "I have the result.\n\n"}
            parts.update({k: "Next I will " + k + " the item.\n\n" for k in ACTIONS})
            h = c.prompt(fmt)
            tokens = {
                k: tok.encode(h + v + START, add_special_tokens=False)
                for k, v in parts.items()
            }
            assert seq == tokens["empty"]
            for k in ACTIONS[1:]:
                assert (
                    sum(
                        x != z
                        for x, z in zip(tokens[ACTIONS[0]], tokens[k], strict=True)
                    )
                    == 1
                )
            label = c.calls[0]["name"]
            ans = (
                "pin"
                if label.startswith("pin_")
                else (
                    "change"
                    if label.startswith(("set_", "edit_", "change_"))
                    else "check"
                )
            )
            index = tok.encode(h + a["response"], add_special_tokens=False)
            e = tokens["actual"]
            record = dict(
                uid=c.uid,
                panel=panel,
                old=a["status"],
                new=b["status"],
                role=ans,
                target=y,
                damaged=a["status"] == "ok" and b["status"] == "name",
                preface=len(e) - len(seq),
                emitted=(
                    index[len(e)]
                    if index[: len(e)] == e and len(index) > len(e)
                    else None
                ),
            )
            yield record, tokens


def report(rows):
    cats = defaultdict(list)
    for r in rows:
        cats["all"].append(r)
        cats[r["panel"]].append(r)
        cats[r["role"]].append(r)
        if r["damaged"]:
            cats["damaged"].append(r)
            cats["damaged_" + r["panel"]].append(r)
        if r["old"] == "ok":
            cats["old_success"].append(r)
    out = {}
    for k, l in cats.items():
        t = {"n": len(l), "targets": Counter(x["role"] for x in l)}
        for name in ("base", "stage-fence"):
            valid = [x for x in l if x["emitted"] is not None]
            labels = list(l[0]["measure"])
            m = {
                label: sum(x["measure"][label][name]["win"] for x in l)
                for label in labels
            }
            m["matched"] = sum(x["measure"][x["role"]][name]["win"] for x in l)
            acc = Counter()
            for x in l:
                z = x["measure"]
                acc[
                    str(int(z["empty"][name]["win"]))
                    + str(int(z["actual"][name]["win"]))
                ] += 1
            t[name] = dict(
                correct=m,
                changes=acc,
                valid_actual=len(valid),
                same_actual=sum(
                    x["measure"]["actual"][name]["top"] == x["emitted"] for x in valid
                ),
            )
        out[k] = t
    return out


@torch.inference_mode()
def main():
    p = ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--check", action="store_true")
    arg = p.parse_args()
    data = list(entries())
    x = [z[0] for z in data]
    ids = sorted(
        [
            (len(seq), i, k, seq)
            for i, (_, row) in enumerate(data)
            for k, seq in row.items()
        ]
    )
    print("compiled", len(x), len(ids), Counter(r["panel"] for r in x), flush=True)
    if arg.check:
        return
    m = model_at(device=arg.device)
    sha = fingerprint(m)
    name = "stage-fence"
    ops = read(WORK / "plans" / name)
    assert {w.layer for w in ops} == {17}
    t = perf_counter()
    for start in range(0, len(ids), 8):
        take = ids[start : start + 8]
        seq = tensors([e for _, _, _, e in take], m.device)
        base, ref = input_at(m, seq, [m.model.layers[17]])
        if not start:
            assert torch.equal(suffix(m, 17, ref), base)
        with variant(m, ops):
            edit = suffix(m, 17, ref)
            if not start:
                assert torch.equal(
                    m(**seq, logits_to_keep=1, use_cache=False).logits[:, 0], edit
                )
        for i, (_, j, k, _) in enumerate(take):
            y = x[j]["target"]
            slot = x[j].setdefault("measure", {}).setdefault(k, {})
            for tag, v in [("base", base[i]), (name, edit[i])]:
                z = int(v.argmax())
                mrg = (
                    v[y].float() - torch.maximum(v[:y].max(), v[y + 1 :].max()).float()
                )
                slot[tag] = dict(top=z, win=z == y, margin=float(mrg))
        del ref
        if start % 64 == 0:
            print(start, len(ids), round(perf_counter() - t, 1), flush=True)
    assert fingerprint(m) == sha
    s = report(x)
    save(OUT / f"preface-{arg.device}.json", dict(arms=ACTIONS, summary=s, rows=x))
    print("damaged", s["damaged"], flush=True)


if __name__ == "__main__":
    main()
