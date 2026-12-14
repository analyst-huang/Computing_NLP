"""Measure unrelated text drift and short answer exact accuracy."""

from .common import OUT, save, torch
from .fluency import logits, compare
from .free import run, probe_path
from .plain import PASSAGES, SHORT
from .summary import rows
from collections import defaultdict, Counter
import json


@torch.inference_mode()
def test(m, name, base, truth):
    ref, y = logits(m, PASSAGES)
    assert torch.equal(truth, y)
    result = compare(base, ref, truth)
    device = m.device.type
    run(m, name, ["plain"], record_ids=True)
    ok = rows(name, "plain", device)
    responses = list(
        map(json.loads, probe_path(name, "plain", device).read_text().splitlines())
    )
    pairs = defaultdict(Counter)
    review = {}
    for record, x, (group, prompt, expected) in zip(ok, responses, SHORT, strict=True):
        success = record.ok and x["response"].strip() == expected
        review[record.uid] = dict(
            response=x["response"], expected=expected, state=record.state, ok=success
        )
        for g in (group, "all"):
            pairs[g]["n"] += 1
            pairs[g]["ok"] += int(success)
            pairs[g]["tool"] += int(x["any"])
            pairs[g]["malformed"] += int(x["malformed"])
    save(
        OUT / f"ordinary-{device}-{name}.json",
        dict(continuations=result, exact=pairs, checks=review),
    )
    print(
        "language",
        name,
        result["n"],
        result["changed"],
        round(result["mean_kl"], 6),
        pairs["all"],
        flush=True,
    )
