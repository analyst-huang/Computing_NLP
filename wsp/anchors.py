"""Teacher-forced diagnostics of decision positions on independent problems.

The reference string locates decision points only. No loss or derivatives are
computed. A divergence here need not be an incorrect unordered tool call.
"""

from dataclasses import dataclass
import bisect
import json
import random

from .probe import OPEN, CLOSE, torch, positions, formatter
from . import arguments, external, synthetic


@dataclass
class Frame:
    uid: str
    group: str
    ids: list
    events: list  # (index of token PREDICTED, role)
    regions: list  # 0 template, 1 schema, 2 user, 3 assistant


def fragments(c, eos):
    if not c.calls:
        return
    for i, call in enumerate(c.calls):
        yield OPEN, "start" if i == 0 else "again"
        yield '\n{"name": "', ""
        yield call["name"], "name"
        yield '", "arguments":', "endname"
        fields = list(call["arguments"].items())
        if not fields:
            yield " {}", "empty"
            yield "}\n", ""
        else:
            yield ' {"', "nonempty"
            for j, (key, value) in enumerate(fields):
                yield key, "key"
                yield '": ', ""
                text = json.dumps(value, ensure_ascii=False)
                string = isinstance(value, str)
                if string:
                    yield '"', ""
                    text = text[1:-1]
                if text:
                    verbatim = text.lower() in c.messages[0]["content"].lower()
                    yield text, "literal" if verbatim else "convert"
                sep = '"' if string else ""
                if j + 1 < len(fields):
                    yield sep + ', "', "comma"
                else:
                    yield sep + "}}\n", "close"
        yield CLOSE, "tag"
        if i + 1 < len(c.calls):
            yield "\n", "more"
        else:
            yield eos, "stop"


def render(c, tok, handler, include_endname=False):
    text = c.prompt(handler)
    cut = len(text)
    boundaries = []
    for s, role in fragments(c, tok.eos_token):
        if role and (include_endname or role != "endname"):
            boundaries.append((len(text), role))
        text += s
    if c.calls:
        assert text[cut:] == c.answer() + tok.eos_token, (c.uid, text[cut:], c.answer())
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ends = [end for start, end in enc.offset_mapping]
    events = []
    for offs, role in boundaries:
        k = bisect.bisect_right(ends, offs)
        if k < len(ends) and (not events or k > events[-1][0]):
            events.append((k, role))
    if not c.calls:
        events.append((len(ends), "abstain"))
    schema_a = text.find("\n<tools>\n")
    schema_b = text.find("\n</tools>")
    user_a = text.rfind("<|im_start|>user\n", 0, cut) + len("<|im_start|>user\n")
    user_b = text.find("<|im_end|>", user_a, cut)
    regions = [
        (
            1
            if schema_a >= 0 and schema_a < end <= schema_b
            else 2 if user_a < end <= user_b else 3 if end > cut else 0
        )
        for end in ends
    ]
    return Frame(c.uid, c.group, enc.input_ids, events, regions)


def frames(cases, tok, include_endname=False):
    handler = formatter()
    return [render(c, tok, handler, include_endname) for c in cases]


def panel_frames(kind, tok):
    return frames(
        select(kind.removeprefix("syntax_")), tok, include_endname=kind.startswith("syntax_")
    )


def batches(data, pad, batch_size=10, max_tokens=10500):
    from transformers import BatchEncoding

    ordered = sorted(data, key=lambda f: len(f.ids))
    while ordered:
        size = min(batch_size, len(ordered))
        while size > 1 and size * len(ordered[size - 1].ids) > max_tokens:
            size -= 1
        group, ordered = ordered[:size], ordered[size:]
        width = len(group[-1].ids)
        ids, mask, regions, events = [], [], [], []
        for i, f in enumerate(group):
            n = width - len(f.ids)
            ids.append([pad] * n + f.ids)
            mask.append([0] * n + [1] * len(f.ids))
            regions.append([0] * n + f.regions)
            for pos, role in f.events:
                events.append(
                    (i, pos - 1 + n, f.ids[pos] if pos < len(f.ids) else -1, f.uid, f.group, role)
                )
        x = BatchEncoding(
            dict(
                input_ids=torch.tensor(ids, device="cuda"),
                attention_mask=torch.tensor(mask, device="cuda"),
            )
        )
        x["position_ids"] = positions(x)
        yield x, events, torch.tensor(regions, device="cuda")


def select(kind):
    if kind in ("prod_design", "prod_dev", "prod_hold"):
        from .product import suite

        return sorted(suite(kind), key=lambda c: c.group)
    if kind in ("polarity_dev", "polarity_hold"):
        from .polarity import suite

        return sorted(suite(kind), key=lambda c: c.group)
    if kind in ("if_design", "if_dev", "if_hold"):
        from .conditions_after import suite

        return sorted(suite(kind), key=lambda c: c.group)
    if kind in ("wait_design", "wait_dev", "wait_hold"):
        from .defer import suite

        return sorted(suite(kind), key=lambda c: c.group)
    if kind == "dep_alias":
        from .transfer import renamed

        return list(renamed())
    if kind in ("bundle_dev", "bundle_hold"):
        from .bundles import suite

        return sorted(suite(kind), key=lambda c: c.group)
    if kind in ("dep_dev", "dep_design"):
        from . import dependency

        return list(dependency.suite(kind))
    if kind == "explain":
        from .explanations import cases

        return cases()
    if kind in ("empty_dev", "empty_design"):
        from . import empty

        return list(empty.suite(kind))
    if kind in ("slot_dev", "slot_design"):
        from . import slots

        return list(slots.suite(kind))
    if kind == "hard":
        from . import workflows, diverse

        return workflows.suite("flow") + diverse.suite("mix")
    if kind in ("design", "dev"):
        return list(arguments.suite(kind)) + synthetic.suite(kind)
    if kind == "xdev":
        return external.split()[0]
    if kind == "quick":
        dev = external.split()[0]
        rng = random.Random(48235)
        return (
            list(arguments.suite("dev"))
            + synthetic.suite("dev")
            + rng.sample(dev[:384], 128)
            + rng.sample(dev[384:], 64)
        )
    raise ValueError(kind)
