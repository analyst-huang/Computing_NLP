"""Record exact returned token IDs on independent confirmation prompts.

The delegate passes inputs straight through to generate. It saves only a
slice of the completed return value, prior to trimming or detokenization.
No hooks, logits, extra model calls or changes to decoding. Never imported
by any benchmark launcher or evaluator.
"""

import json
from .common import WORK, save
from .stimuli import resources


def folder(device, label, panel):
    return WORK / "emitted" / device / f"{label}--{panel}"


def trim(row, end):
    return row[: row.index(end) + 1] if end in row else row


class Returned:
    def __init__(self, model, panel, path, data, label):
        self.model = model
        self.device = model.device
        self.config = model.config
        self.out = folder(self.device.type, label, panel)
        self.i = len(path.read_text().splitlines()) if path.exists() else 0
        self.data = data
        for start in range(0, self.i, 4):
            assert (self.out / f"{start}.json").is_file()

    def generate(self, **kw):
        original = self.model.generate(**kw)
        width = kw["input_ids"].shape[1]
        ids = original[:, width:].tolist()
        end = kw["eos_token_id"]
        group = self.data[self.i : self.i + 4]
        rows = [[c.uid, trim(r, end)] for c, r in zip(group, ids, strict=True)]
        where = self.out / f"{self.i}.json"
        if where.exists():
            assert rows == json.loads(where.read_text())
        else:
            save(where, rows)
        self.i += len(ids)
        return original


def verify(device, label, panel, raw):
    tokenizer, _ = resources()
    dest = folder(device, label, panel)
    assert set(dest.glob("*.json")) == {
        dest / f"{j}.json" for j in range(0, len(raw), 4)
    }
    result = []
    for start in range(0, len(raw), 4):
        logs = json.loads((dest / f"{start}.json").read_text())
        for (uid, row), decoded in zip(logs, raw[start : start + 4], strict=True):
            assert uid == decoded["uid"]
            assert len(row) == decoded["tokens"]
            assert (
                decoded["response"]
                == tokenizer.decode(row, skip_special_tokens=True).strip()
            )
            assert decoded["truncated"] == (tokenizer.eos_token_id not in row)
            result.append(row)
    return result
