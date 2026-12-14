"""Natural decode check for first-divergence explanations on external dev.

Given the exact nine-part attribution, generate the largest positive
contributor alone and remove it from the full program. For the cases in
which this leader is not both individually sufficient and deletion-sensitive
at the controlled prefix, also check the top two jointly. No weight design
or scoring uses these restricted, selected-case interventions.
"""

from collections import defaultdict
from time import perf_counter
import json, hashlib
from wsp.generate import generate
from .common import WORK, OUT, torch, model_at, save, digest
from .external_turns import groups, TAG, P
from .branches import Program
from .summary import get
from .sessions import status
from .cache_attribution import histories
from .stimuli import resources
from .emitted import Returned, verify
from .free import fingerprint, cases
from .landmarks import event


def decisions(report):
    keys = report["tags"]
    all_bits = (1 << len(keys)) - 1
    for i, r in enumerate(report["items"]):
        assert r["matches"] and list(r["allocation"]) == keys
        positive = sorted(range(len(keys)), key=lambda k: -r["allocation"][keys[k]])
        bit = 1 << positive[0]
        assert r["allocation"][keys[positive[0]]] > 0
        masks = {"only": bit, "remove": all_bits ^ bit}

        def top(mask):
            return int(report["scores"][str(mask)][i][0])

        if top(bit) != r["updated"] or top(all_bits ^ bit) == r["updated"]:
            pair = bit | (1 << positive[1])
            masks.update(only_two=pair, remove_two=all_bits ^ pair)
        yield i, r, [keys[k] for k in positive[:2]], masks


@torch.inference_mode()
def audit(m):
    start = perf_counter()
    file = OUT / "cache-attribution-cuda.json"
    report = get(file)
    parent = OUT / "external-turns-cuda.json"
    assert report["previous"] == digest(parent)
    prev = get(parent)
    ori = histories(prev["base"], "base")
    edit = histories(prev["modified"], TAG)
    original = fingerprint(m)
    assert original == report["origin"]
    arms = groups()
    assert list(arms) == report["tags"]
    p = Program(m, arms)
    data = cases(P)
    key = {c.uid: i for i, c in enumerate(data)}
    details = {}
    focus = defaultdict(list)
    for i, r, order, masks in decisions(report):
        uid = r["uid"]
        details[uid] = dict(
            order=order, win=r["win"], old=r["before"], new=r["after"], results={}
        )
        for label, mask in masks.items():
            focus[mask].append((i, r, label))
    token, _ = resources()
    root = WORK / "external-paths"
    trials = {}
    for mask, items in sorted(focus.items()):
        chosen = sorted({key[r["uid"]] // 4 for i, r, l in items})
        rows = [z for g in chosen for z in data[4 * g : 4 * g + 4]]
        filename = root / f"{mask}.jsonl"
        tag = "development-" + str(mask)
        with p.changed(mask):
            sha = fingerprint(m)
            diff = [k for i, k in enumerate(p.tags) if (1 << i) & mask]
            meta = dict(
                mask=mask, composed=diff, sha=sha, input=digest(file), batches=chosen
            )
            info = filename.with_suffix(".source.json")
            if info.exists():
                assert get(info) == meta
            else:
                assert not filename.exists()
                save(info, meta)
            observed = Returned(m, "external-paths", filename, rows, tag)
            out = generate(observed, token, rows, filename, batch_size=4)
        transcripts = verify("cuda", tag, "external-paths", out)
        replies = {
            c.uid: (c, r, y) for c, r, y in zip(rows, out, transcripts, strict=True)
        }
        for i, r, l in items:
            uid = r["uid"]
            c, raw, seq = replies[uid]
            assert raw["uid"] == c.uid == uid
            actual = event(seq, ori[uid], r["step"], r["updated"], r["old"])
            aim = int(report["scores"][str(mask)][i][0])
            clamped = (
                "original"
                if aim == r["old"]
                else "updated" if aim == r["updated"] else "third"
            )
            if actual != "earlier":
                assert actual == clamped and seq[r["step"]] == aim
            state = status(c, raw)
            details[uid]["results"][l] = dict(
                mask=mask,
                controlled=clamped,
                natural=actual,
                status=state,
                matches_edited=(state == "ok") == r["win"],
                same_original=seq == ori[uid],
                same_edited=seq == edit[uid],
            )
        trials[mask] = dict(
            **meta,
            replies=digest(filename),
            token_ids=hashlib.sha256(json.dumps(transcripts).encode()).hexdigest(),
        )
        print(mask, diff, len(rows), round(perf_counter() - start, 1), flush=True)
    assert fingerprint(m) == original
    save(
        OUT / "external-paths.json",
        dict(
            previous=digest(file),
            source=original,
            recipe=digest(WORK / "plans" / TAG / "recipe.json"),
            tags=p.tags,
            trials=trials,
            rows=details,
        ),
    )


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    audit(model_at(device="cuda"))
