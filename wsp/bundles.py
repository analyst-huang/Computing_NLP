"""Stress test for losing a later field or another call when encouraging '}'.

No features or update vectors are computed from these problems. Multiple
requests share a signature, and callers sometimes supply a default explicitly.
"""

from .probe import Case
from .synthetic import BOOK, msg, prior, request, signature
from .workflows import schema


def suite(split):
    start = {"bundle_dev": 12, "bundle_hold": 24}[split]
    for i in range(start, start + 12):
        obj, field, prefix, *_ = BOOK[i]
        stem = obj.replace(" ", "_")
        ident = dict(type="string", description=f"ID of one {obj}.")
        bins = ["Amber", "Sky", "Forest", "Silver", "Ruby", "Pearl"]
        b, c = bins[i % 6], bins[(i + 1) % 6]
        first, second = f"{prefix}{73 + i}", f"{prefix}{168 - i}"
        stash = ["file", "record", "save"][i % 3] + "_" + stem
        check = ["read", "get", "find"][i % 3] + "_" + stem + "_folder"
        store = schema(
            stash,
            f"Save a copy of one {obj} in a named folder.",
            {field: ident, "folder": dict(type="string", description="Target folder name.")},
            {
                "tags": dict(
                    type="array", items={"type": "string"}, description="Labels in order."
                ),
                "publish": dict(type="boolean", description="Share publicly.", default=False),
                "copies": dict(type="integer", description="Number of copies.", default=1),
            },
        )
        which = schema(
            check,
            f"Read the name of the current folder for one {obj}.",
            {field: ident},
            {
                "history": dict(
                    type="boolean", default=False, description="Also return its earlier folders."
                )
            },
        )
        if i % 2:
            for tool in (store, which):
                props = tool["parameters"]["properties"]
                tool["parameters"]["properties"] = dict(reversed(list(props.items())))
        distract = [signature(start + (i + k + 1) % 12, k % 2) for k in range(i % 4)]
        tools = [store, *distract, which] if i % 3 else [which, *distract, store]

        def write(code, folder, **extras):
            return request(stash, **{field: code, "folder": folder, **extras})

        def read(code, **extras):
            return request(check, **{field: code, **extras})

        q = f"Save {obj} {first} in the {b} folder"
        q2 = f"Which folders currently hold {obj} IDs {first} and {second}?"
        then = f"Find which folder holds {obj} {first}, then save {obj} {second} in that folder."
        answered = [msg(then), *prior(read(first), {"folder": c})]
        for label, question, expected in [
            ("two_required", q + ".", [write(first, b)]),
            ("one_optional", q + " with four copies.", [write(first, b, copies=4)]),
            (
                "several_optional",
                q + " with four copies and publish it publicly.",
                [write(first, b, copies=4, publish=True)],
            ),
            (
                "explicit_false",
                q + " with 'publish' explicitly set to false.",
                [write(first, b, publish=False)],
            ),
            (
                "list_scalar",
                q + " with tags 'park' and 'rain' in that order, and three copies.",
                [write(first, b, tags=["park", "rain"], copies=3)],
            ),
            ("twice", q2, [read(first), read(second)]),
            (
                "per_call",
                q + f", and save {obj} {second} in {c} with exactly two copies.",
                [write(first, b), write(second, c, copies=2)],
            ),
            (
                "both_tools",
                q + f". Also find the current and previous folders for {obj} {second}.",
                [write(first, b), read(second, history=True)],
            ),
            ("dependency", then, [read(first)]),
            ("resolved", answered, [write(second, c)]),
            ("done", [*answered, *prior(write(second, c), {"saved": True})], []),
            ("unsupported", f"Rename the {b} folder to {c}.", []),
        ]:
            messages = [msg(question)] if isinstance(question, str) else question
            yield Case(f"bundle_{i}_{label}", label, messages, tools, expected, obj)
