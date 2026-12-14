"""Parse the original concurrent console output without touching the runner.

The five arguments to print() need not share a single write. A worker can
print a step header in the middle of a DONE record. Use an observed DONE
token, both counts and its literal ID. Never synthesize a missing ID. Check
the corresponding completed rows separately before accepting a handoff.
"""
import re

TRACE = "Traceback (most recent call last):"
ID = re.compile(r"((?:multi_turn_|memory_)[a-zA-Z0-9_-]+?)(?=ID:|\s|--|$)")
STEP = re.compile(r"ID: \S+?, Turn: \d+, Step: ")


def events(block):
    out = []
    for n, part in enumerate(block.split("DONE")[1:],1):
        # Ignore identifiers in step headers, keeping the digits after
        # Step: in case they are fused with a print argument.
        prefix = STEP.sub(" ",part[:1024])
        match = ID.search(prefix)
        if not match:
            raise ValueError("Unrecognized completion identifier")
        ids = re.findall(r"\d+",prefix[:match.start()])
        assert len(ids)>=2
        if out:
            total = out[0][1]
            assert total in ids or any(v.endswith(total) for v in ids)
        else:
            total = ids[-1]
        assert int(total)>=n
        assert any(v.endswith(str(n)) for v in ids[:-1])
        out.append((str(n),total,match[1]))
    assert len(set(v[2] for v in out))==len(out)
    return out


def done(log):
    flat=[e for block in log.split(TRACE) for e in events(block)]
    assert len(set(k for i,j,k in flat))==len(flat)
    return flat

