"""Guardrails for replaying observed choices. No benchmark or test items."""

from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from .common import torch
from .emitted import Returned, trim
from .branches import shapley, diverge, analyze, subsets
from .double import mapping, split, join, variants


class Unit(TestCase):
    def test_keeps_matched_and_recovers_misses(self):
        from .matched_cache import revised, control

        label = next(str(k) for k in range(1000) if control("demo", str(k)))
        data = [
            dict(uid=label, old=1, updated=2, step=0, win=True),
            dict(uid="failure", old=1, updated=2, step=4, win=False),
        ]
        tags = ["send", "gate"]
        matrix = {
            k: np.array([[v, z], [3, z]])
            for k, v, z in [
                ("0", 1, -3),
                ("1", 2, 1),
                ("2", 1, -2),
                ("3", 2, 2),
                ("last", 2, 1),
                ("earlier", 1, -1),
            ]
        }
        prev = analyze(tags, data, matrix)
        baseline = dict(tags=tags, items=data, n=2, scores=matrix, summary=prev)
        first = {k: t[0].tolist() for k, t in matrix.items()}
        second = dict(first)
        second["1"], second["2"] = second["2"], second["1"]
        out = revised("demo", baseline, {label: second, "failure": second})
        self.assertEqual(out["corrected"], 1)
        self.assertEqual(out["combined"]["all"]["matched"], 2)
        self.assertEqual(out["comparisons"]["matched_control"]["changed_leader"], 1)
        self.assertEqual(out["comparisons"]["mismatch"]["subset_flips"], 4)
        self.assertEqual(out["items"][0]["allocation"], data[0]["allocation"])
        self.assertEqual(out["items"][1]["allocation"], dict(send=1, gate=4))
        self.assertEqual(prev["all"]["matched"], 1)
        with self.assertRaises(AssertionError):
            revised("demo", baseline, {label: first})
        with self.assertRaises(AssertionError):
            revised(
                "demo", baseline, {label: second, "failure": {**first, "3": [1, 0]}}
            )

    def test_subset_order(self):
        for mask in range(512):
            self.assertEqual(
                list(subsets(mask)), [i for i in range(mask + 1) if (i & mask) == i]
            )

    def test_map(self):
        p = mapping()
        j = torch.arange(384)
        self.assertTrue(torch.equal(p["role"][p["cube"]], j))
        self.assertTrue(torch.equal(p["role"] // 8 % 12, j // 16 % 12))
        self.assertTrue(torch.equal(p["role"] % 8, j % 8))

    def test_scope(self):
        g = torch.arange(128).reshape(16, 8).bfloat16()
        u = g.flip(1)
        c = split(g, u)
        x, y = join(c)
        self.assertTrue(torch.equal(x, g) and torch.equal(y, u))
        saved = dict(variants(c, c + 42, c + 2, "role"))
        self.assertTrue(torch.equal(saved["across"][:, :, 1:3], c[:, :, 1:3] + 42))
        self.assertTrue(torch.equal(saved["across"][:, :, 3:], c[:, :, 3:]))
        self.assertTrue(
            torch.equal(saved["own_left_cue"][:, 0, 0], c[torch.arange(16) ^ 1, 0, 0])
        )
        self.assertTrue(
            torch.equal(
                saved["own_left_proposed"][:, 0, 4:], c[torch.arange(16) ^ 8, 0, 4:]
            )
        )
        self.assertTrue(torch.equal(saved["switch"][:, :, 1:3], c.flip(1)[:, :, 1:3]))
        self.assertTrue(torch.equal(saved["switch"][:, :, 4:], c[:, :, 4:]))

    def test_paired(self):
        self.assertEqual(diverge([1, 2, 4], [1, 2, 7, 3]), (2, 4, 7))
        with self.assertRaises(ValueError):
            diverge([3], [3, 5])
        np.testing.assert_allclose(shapley(np.array([0.0, 1.0, 2.0, 9.0]), 2), [4, 5])
        ne = np.array([-3, -1, 1, 4, 2, 1, 0, 6], np.float64)
        np.testing.assert_allclose(shapley(ne[:, None], 3).sum(0), [9])
        rows = [
            dict(old=1, updated=2, step=1, win=True),
            dict(old=1, updated=2, step=1, win=False),
        ]
        m = {
            k: np.array([[u, x], [3, x]])
            for k, u, x in [
                ("0", 1, -1),
                ("1", 1, -1),
                ("2", 2, 2),
                ("3", 2, 4),
                ("last", 2, 2),
                ("earlier", 1, -1),
            ]
        }
        z = analyze(["A", "B"], rows, m)
        self.assertEqual(z["all"]["matched"], 1)
        self.assertEqual(z["loss"]["matched"], 0)
        self.assertEqual(z["win"]["by_component"]["B"]["alone"], 1)
        self.assertEqual(z["win"]["by_component"]["B"]["without_reverted"], 1)
        self.assertEqual(z["win"]["by_component"]["A"]["mean"], 1)

    def test_record(self):
        out = torch.arange(12).view(2, 6)
        ids = out[:, :2]
        seen = {}

        def gen(**kw):
            seen.update(kw)
            return out

        m = SimpleNamespace(generate=gen, device=torch.device("cpu"), config={})
        data = [SimpleNamespace(uid=s) for s in ("x", "y")]
        with TemporaryDirectory() as tmp, patch(
            "miwsp.emitted.folder", return_value=Path(tmp)
        ):
            a = Returned(m, "independent", Path(tmp) / "demo.jsonl", data, "diagnostic")
            emitted = a.generate(
                input_ids=ids, eos_token_id=4, max_new_tokens=512, do_sample=False
            )
            self.assertIs(emitted, out)
            self.assertIs(seen["input_ids"], ids)
            self.assertFalse(seen["do_sample"])
            self.assertEqual(seen["max_new_tokens"], 512)
            self.assertEqual(
                json.loads((Path(tmp) / "0.json").read_text()),
                [["x", [2, 3, 4]], ["y", [8, 9, 10, 11]]],
            )
        self.assertEqual(trim([2, 1, 1, 4], 1), [2, 1])


if __name__ == "__main__":
    # Numerical probe with real BF16 modules and exact identity checks.
    from .common import WORK, model_at, tensors
    from .branches import Program
    from .weights import read
    from .free import fingerprint, cases
    from .stimuli import resources

    m = model_at()
    old = fingerprint(m)
    choices = ["timing", "field", "jointlocal", "steady", "feed16", "vfull", "onlymenu"]
    p = Program(m, {k: read(WORK / "plans" / ("stage-" + k)) for k in choices})
    tk, fmt = resources()
    batch = [
        tk.encode(c.prompt(fmt), add_special_tokens=False) for c in cases("role")[:2]
    ]
    subset = tensors(batch, m.device)
    with torch.inference_mode():
        z = {k: val for k, val in p.check(subset, True)}
        assert torch.equal(z["0"], z["revert"])
        assert len(z) == 2 ** len(choices) + 3
        assert not torch.equal(z["0"], z[str(p.all)])
        assert old == fingerprint(m)
    print(len(z), "arms and exact reversion verified")
