"""Generate and diagnose independent probe responses with the baseline decoder."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import time
from .probe import BASE, WORK, EVIDENCE, OPEN, CLOSE, CALL_ID, load_model, formatter, encode, torch


def canonical(x):
    # Strict on names, types, and supplied optional arguments. Order of distinct
    # calls and JSON object properties is irrelevant. Keep duplicate calls.
    return sorted(json.dumps(c, sort_keys=True, ensure_ascii=False) for c in x)


def diagnosis(c, response, handler, nout, truncated, first):
    tags = (response.count(OPEN), response.count(CLOSE))
    try:
        calls = handler._extract_tool_calls(response)
        decoded = handler.decode_ast(response, "Python", True)
        invalid = len(calls) != len(decoded) or any(
            not isinstance(v, dict)
            or not isinstance(v.get("name"), str)
            or not isinstance(v.get("arguments"), dict)
            for v in calls
        )
    except (ValueError, TypeError, AttributeError, KeyError):
        calls = []
        invalid = True
    malformed = invalid or tags != (len(calls), len(calls))
    expected = c.calls
    if malformed:
        status = "format"
    elif not expected:
        status = "spurious" if calls else ("empty" if not response else "ok")
    elif not calls:
        status = "no_call"
    elif len(calls) != len(expected):
        status = "too_few" if len(calls) < len(expected) else "too_many"
    elif Counter(k["name"] for k in calls) != Counter(k["name"] for k in expected):
        status = "name"
    elif canonical(calls) != canonical(expected):
        status = "args"
    else:
        status = "ok"
    return dict(
        uid=c.uid,
        group=c.group,
        family=c.family,
        status=status,
        first=bool(first),
        any=bool(calls),
        n=len(calls),
        expected=len(expected),
        malformed=malformed,
        truncated=truncated,
        tokens=nout,
        response=response,
    )


def summarize(records):
    table = defaultdict(Counter)
    for r in records:
        for group in (r["group"], "ALL+", "ALL") if r["expected"] else (r["group"], "ALL-", "ALL"):
            t = table[group]
            t["total"] += 1
            t[r["status"]] += 1
            for k in ("first", "any", "malformed", "truncated", "tokens"):
                t[k] += int(r[k])
    return dict(sorted(table.items()))


@torch.inference_mode()
def generate(model, tok, cases, path, batch_size=4):
    handler = formatter()
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    assert [c.uid for c in cases[: len(records)]] == [r["uid"] for r in records]
    if len(records) < len(cases):
        assert len(records) % batch_size == 0
    begin = time.monotonic()
    with path.open("a") as fp:
        for i in range(len(records), len(cases), batch_size):
            group = cases[i : i + batch_size]
            x = encode(tok, [c.prompt(handler) for c in group], model.device)
            width = x.input_ids.shape[1]
            assert width + 512 <= model.config.max_position_embeddings
            out = model.generate(
                **x,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for case, ids in zip(group, out[:, width:].tolist()):
                truncated = tok.eos_token_id not in ids
                if not truncated:
                    ids = ids[: ids.index(tok.eos_token_id) + 1]
                response = tok.decode(ids, skip_special_tokens=True).strip()
                r = diagnosis(case, response, handler, len(ids), truncated, ids[0] == CALL_ID)
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")
                records.append(r)
            fp.flush()
            if len(records) % 64 == 0:
                print(
                    len(records),
                    round(time.monotonic() - begin, 2),
                    summarize(records)["ALL"],
                    flush=True,
                )
    return records


def dataset(name):
    if name in ("prod_design", "prod_dev", "prod_hold"):
        from .product import suite

        return sorted(suite(name), key=lambda c: c.group)
    if name in ("polarity_dev", "polarity_hold"):
        from .polarity import suite

        return sorted(suite(name), key=lambda c: c.group)
    if name in ("if_design", "if_dev", "if_hold"):
        from .conditions_after import suite

        return sorted(suite(name), key=lambda c: c.group)
    if name in ("wait_design", "wait_dev", "wait_hold"):
        from .defer import suite

        return sorted(suite(name), key=lambda c: c.group)
    if name == "dep_alias":
        from .transfer import renamed

        return list(renamed())
    if name in ("bundle_dev", "bundle_hold"):
        from .bundles import suite

        return sorted(suite(name), key=lambda c: c.group)
    if name in ("dep_design", "dep_dev", "dep_hold"):
        from .dependency import suite

        return list(suite(name))
    if name in ("empty_design", "empty_dev", "empty_hold"):
        from .empty import suite

        return list(suite(name))
    if name in ("slot_design", "slot_dev", "slot_hold"):
        from .slots import suite

        return list(suite(name))
    if name in ("xdev", "xtest"):
        from .external import split

        return split()[int(name == "xtest")]
    if name in ("flow", "flow_hold"):
        from .workflows import suite

        return suite(name)
    if name in ("mix", "mix_hold"):
        from .diverse import suite

        return suite(name)
    if name in ("arg", "arg_hold"):
        from .arguments import suite

        return list(suite("dev" if name == "arg" else "hold"))
    from .synthetic import suite

    return suite(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("data", nargs="+")
    parser.add_argument("--checkpoint", type=Path, default=BASE)
    parser.add_argument("--plans", type=Path)
    parser.add_argument("--factors", type=Path, default=WORK / "factors.pt")
    args = parser.parse_args()
    model, tok = load_model(args.checkpoint)
    if args.plans:
        from .edits import inject

        assert args.checkpoint == BASE
        specs = json.loads(args.plans.read_text())[args.name]
        factors = torch.load(args.factors, weights_only=True, map_location="cpu")
        inject(model, specs, factors)
    for ds in args.data:
        cases = dataset(ds)
        stem = f"{ds}-{args.name}"
        records = generate(model, tok, cases, WORK / "probe" / (stem + ".jsonl"))
        table = json.dumps(summarize(records), indent=2) + "\n"
        print(stem, table)
        (EVIDENCE / (stem + ".json")).write_text(table)
