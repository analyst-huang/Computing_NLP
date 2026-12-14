"""Eligibility beyond the verb in the tool name.

Match query and schema reversals within a family. Opaque catalog codes
carry no action labels. Vary the place supplying the action semantics.
Keep the construction and development surfaces different.
"""

from .capability import BOOK, SPLIT, named, msg, request, Case


def requests(split):
    dev = split == "dev"
    for i in SPLIT[split]:
        obj, foil, *verbs = BOOK[i]
        for side in (0, 1):
            for mode in ("opaque", "reverse", "many"):
                tool, code, _ = named(i, 0, side)
                (key,) = tool["parameters"]["required"]
                neighbor = lambda n, k: named((i + n) % 12 + i // 12 * 12, 0, k)[0]
                tools = [tool]
                if mode == "many":
                    tools = [neighbor(2, 1), neighbor(7, 0), neighbor(4, 1)]
                    tools.insert((i + side) % 4, tool)
                else:
                    tool["name"] = f"{'op' if dev else 'service'}_{700+i}"
                    tools.insert(i % 2, neighbor(10, side))
                if mode == "reverse":
                    action = verbs[side + 2]
                    tool["description"] = (
                        f"Use this to {action} the {obj} identified by the input code."
                        if dev
                        else f"Allows you to {action} a particular {obj}."
                    )
                call = request(tool["name"], **{key: code})
                for ok in (True, False):
                    k = side if ok else 1 - side
                    need = verbs[k + (2 if mode == "many" else 0)]
                    text = (
                        f"I have a {obj} with reference {code}. Can you {need} it for me now?"
                        if dev
                        else f"My {obj} code is {code}. I need you to {need} it now."
                    )
                    group = "catalog_" + mode + ("_yes" if ok else "_no")
                    yield Case(
                        group + f"_{i}_{side}",
                        group,
                        [msg(text)],
                        tools,
                        [call] if ok else [],
                        obj,
                    )
