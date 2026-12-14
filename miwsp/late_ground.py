"""Rebuild the complete development review of suppressed calls.

All 94 short texts were inspected with the source tool value. This
script retains them, verifies the observed object/value and flags the
one negated paraphrase separately. These checks are descriptive, not
part of any official or development score.
"""

from .summary import get, rows
from .common import OUT, save
from .free import cases, probe_path
from .stimuli import service
import json


def main():
    tag = "stage-goalmenuhigh10"
    record = get(OUT / "afterword-cuda-goalall.json")
    summaries = {}
    unusual = {}
    for panel, body in record["data"][tag].items():
        indicators = body["indicators"]
        sources = []
        for name in (record["base"], tag):
            old = rows(name, panel, "cuda")
            text = list(
                map(
                    json.loads, probe_path(name, panel, "cuda").read_text().splitlines()
                )
            )
            sources.append(list(zip(old, text, strict=True)))
        for c, (a, x), (b, y) in zip(cases(panel), *sources, strict=True):
            assert c.uid == a.uid == b.uid
            info = indicators[c.uid]
            if "changed" in info and "earlier" not in info:
                unusual[c.uid] = dict(
                    before=x["response"], after=y["response"], flags=info
                )
            if "lost" not in info:
                continue
            assert a.received and not b.received and a.ok != b.ok
            observed = json.loads(c.messages[-1]["content"])
            s = service(int(c.uid.split("_")[0][2:]))
            value = observed[s.prop]
            text = y["response"]
            assert s.ids[0] in text and s.ids[1] not in text
            direct = value in text
            if not direct:
                assert value == "standard" and text == "Account H29 is not premium."
            summaries[c.uid] = dict(
                panel=panel,
                object=s.ids[0],
                observed=observed,
                text=text,
                exact_value=direct,
                required=bool(c.calls),
                strict=b.ok,
            )
    assert len(summaries) == 94 and len(unusual) == 2
    assert sum(x["strict"] for x in summaries.values()) == 86
    assert sum(x["exact_value"] for x in summaries.values()) == 93
    save(
        OUT / "late-ground.json",
        dict(
            records=summaries,
            other_changes=unusual,
            n=len(summaries),
            distinct=len({x["text"] for x in summaries.values()}),
            gains=sum(x["strict"] for x in summaries.values()),
            review="Manual check of all records. Statements of the observed property, no explicit claims of a second completed operation.",
        ),
    )


if __name__ == "__main__":
    main()
