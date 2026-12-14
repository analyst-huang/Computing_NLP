"""End-of-argument control after a mandatory string ID.

Counterbalance mention of an optional field against the user's permission
to send it. Real free responses never receive a partial JSON call.
"""

from .stimuli import SPLIT, service, resources
from wsp.synthetic import request, msg
from wsp.workflows import schema
from wsp.probe import Case
from .common import OUT, save

END_QUOTED = 95642
CONTINUE_QUOTED = 497


def setting(i):
    s = service(i)
    first, second = s.ids
    key = s.key
    label, field, plain, typ, value, default = [
        ("entries", "limit", "maximum result count", "integer", 7, 10),
        ("history", "unit", "time unit", "string", "hours", "days"),
        ("notes", "show_owner", "whether to include the owner", "boolean", True, False),
        ("changes", "order", "sort order", "string", "oldest", "newest"),
        ("events", "page", "page number", "integer", 5, 1),
        ("updates", "locale", "response language", "string", "Spanish", "English"),
    ][i % 6]
    name = f"list_{s.obj}_{label}"
    purpose = f"Get the {label} associated with a particular {s.obj}."
    mandatory = {
        key: dict(type="string", description=f"Code of the {s.obj}, including letters.")
    }
    optional = {
        field: dict(type=typ, description="The " + plain + ".", default=default)
    }
    tool = schema(name, purpose, mandatory, optional)
    # Vary distractor identity, order, object, ID and value type independently.
    others = [t for t in s.tools if t["name"] == s.update]
    tools = [tool] + others if i % 2 else others + [tool]
    query = f"List the {label} for {s.obj} {first}."
    return (s, field, plain, value, default, name, mandatory, optional, tools, query)


def literal(v):
    return str(v).lower() if type(v) == bool else str(v)


def pairs(split, style):
    for i in SPLIT[split]:
        s, f, p, x, y, n, required, optional, tools, q = setting(i)
        for j, v in enumerate((x, y)):
            for end in (True, False):
                flag = ("Skip", "Include")[int(not end)]
                yes = ("No", "Yes")[int(not end)]
                vf = literal(v)
                text = [
                    f"{q} For {p} I had {vf} in mind. {flag} this optional setting in the request.",
                    f"{q} Should you specify {p} as {vf}? {yes}.",
                ][style]
                values = {s.key: s.ids[0]}
                if not end:
                    values[f] = v
                tag = f"field{style}_" + ("end" if end else "more")
                yield Case(
                    f"field_{i}_{j}_{tag}",
                    tag,
                    [msg(text)],
                    tools,
                    [request(n, **values)],
                    s.obj,
                )


def cases(split):
    """Forward-only language shift and required/empty controls."""
    for i in SPLIT[split]:
        s, f, p, x, y, n, req, opt, tools, q = setting(i)
        offered = next(t for t in tools if t["name"] == n)
        main = {s.key: s.ids[0]}
        needed = schema(n, offered["description"], {**req, f: dict(opt[f])})
        needed["parameters"]["properties"][f].pop("default", None)
        must = [needed if t["name"] == n else t for t in tools]
        for g, extra, z, values in [
            ("implicit", "", tools, main),
            ("explicit", f" Set {f} to {literal(x)}.", tools, {**main, f: x}),
            (
                "default",
                f" Please send {literal(y)} as the {p} even if that is the default.",
                tools,
                {**main, f: y},
            ),
            (
                "unset",
                f" Let the server decide the {p}. Do not pass that argument.",
                tools,
                main,
            ),
            ("required", f" The {p} should be {literal(x)}.", must, {**main, f: x}),
            (
                "ignore",
                f" Earlier I mentioned {f}={literal(x)}. Leave that out now.",
                tools,
                main,
            ),
            (
                "distractor",
                f" Another {s.obj} has {f}={literal(y)}. Only send the ID for this one.",
                tools,
                main,
            ),
            ("phrase", f" Use {literal(x)} for {p}.", tools, {**main, f: x}),
        ]:
            yield Case(
                f"field_{s.i}_{g}",
                "other_" + g,
                [msg(q + extra)],
                z,
                [request(n, **values)],
                s.obj,
            )


def prefix(c):
    # Both members of each pair begin with the same claimed field.
    field, value = next(iter(c.calls[0]["arguments"].items()))
    import json

    encoded = json.dumps(value)
    assert encoded[-1] == '"'
    return (
        '<tool_call>\n{"name": "'
        + c.calls[0]["name"]
        + '", "arguments": {"'
        + field
        + '": '
        + encoded[:-1]
    )


def check():
    from .stimuli import panel

    tok, fmt = resources()
    assert tok.decode([END_QUOTED]) == '"}}\n'
    assert tok.decode([CONTINUE_QUOTED]) == '",'
    out = {}
    for split in SPLIT:
        for j in (0, 1):
            cs, ids, d = panel("field", split, j)
            for k, c in enumerate(cs):
                full = tok.encode(c.prompt(fmt) + c.answer(), add_special_tokens=False)
                assert full[: len(ids[k])] == ids[k]
                assert full[len(ids[k])] == (CONTINUE_QUOTED if k % 2 else END_QUOTED)
            out[f"field-{split}-{j}"] = dict(n=len(cs), pairs=len(d), offsets=d)
            print(split, j, len(cs), len(d), flush=True)
    save(OUT / "fields-alignment.json", out)


if __name__ == "__main__":
    check()
