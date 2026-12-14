"""Deterministic tests of isolation, controls, scoring and local algebra."""

import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from .weights import Piece, patched, variant, export, read
from .staging import compare
from .release_program import intervals, scramble
from .directions import project
from .factorial import validate, MASKS
from .cube_read import axes, labels
from .stimuli import panel
from .confirm import PANELS, confirmation
from .sessions import specification, identity, advance
from .summary import alignment, Decision, totals, uncertainty
from .bounded import response
from .scope_control import response as limited


class Small:
    def __init__(self, tensors):
        self.data = tensors

    def get_parameter(self, key):
        return self.data[key]


class WeightOps(TestCase):
    def setUp(self):
        self.p = Piece(
            "unit",
            17,
            "gate",
            torch.tensor([0.75]),
            torch.tensor([-1.0, 0.5, 2.0]),
            0.25,
            2,
            1,
        )
        self.w = torch.arange(20, dtype=torch.bfloat16).view(4, 5) / 16

    def test_roundtrip(self):
        with TemporaryDirectory() as where:
            folder = Path(where) / "patch"
            export(folder, [self.p], "sanity check")
            compare([self.p], read(folder))
            with self.assertRaises(FileExistsError):
                export(folder, [self.p], "do not overwrite")
            f = folder / "factors.safetensors"
            f.write_bytes(f.read_bytes() + b"detected change")
            with self.assertRaises(AssertionError):
                read(folder)

    def test_patch(self):
        w = self.w
        other = w.float()
        other[2, 1:4] += 0.25 * 0.75 * torch.tensor([-1.0, 0.5, 2.0])
        self.assertTrue(
            torch.equal(patched(w, self.p.target, [self.p]), other.bfloat16())
        )
        self.assertIs(patched(w, "other", [self.p]), w)
        self.assertFalse(torch.equal(other.bfloat16(), w))

    def test_overlap_and_errors(self):
        intervals([self.p, self.p.changed(row=1)])
        with self.assertRaises(AssertionError):
            intervals([self.p, self.p.changed(column=2)])
        with self.assertRaises(AssertionError):
            self.p.changed(row=4).apply(self.w.clone())
        with self.assertRaises(AssertionError):
            self.p.changed(scale=float("nan")).apply(self.w.clone())

    def test_restore_on_exception(self):
        model = Small({self.p.target: self.w.clone()})
        with self.assertRaises(ValueError):
            with variant(model, [self.p]):
                self.assertFalse(torch.equal(model.data[self.p.target], self.w))
                raise ValueError("intentional")
        self.assertTrue(torch.equal(model.data[self.p.target], self.w))

    def test_matched_shuffle(self):
        column = torch.arange(2048).float().sin()
        x = torch.arange(4096).reshape(2048, 2).float().cos().bfloat16()
        a = Piece("pos", 15, "down", column - x[:, 0].float(), torch.ones(1))
        b = a.changed(label="neg", column=1, write=-column - x[:, 1].float())
        m = Small({a.target: x})
        test = scramble(m, [a, b], 13)
        before = patched(x, a.target, [a, b])
        after = patched(x, a.target, test)
        self.assertTrue(torch.equal(before.sort(0).values, after.sort(0).values))
        self.assertTrue(torch.equal(after[:, 0], -after[:, 1]))
        self.assertFalse(torch.equal(before, after))


class Algebra(TestCase):
    def test_ortho(self):
        z = torch.tensor([1.0, 2.0, 3.0])
        k = project(z, [torch.tensor([1.0, 1.0, 0.0]), torch.tensor([2.0, 2.0, 0.0])])
        self.assertAlmostEqual(float(z @ k), 1.0, places=6)
        self.assertAlmostEqual(float(k[0] + k[1]), 0.0, places=6)
        with self.assertRaises(ValueError):
            project(z, [z])

    def test_product(self):
        x = torch.linspace(-8, 8, 139)
        self.assertTrue(torch.allclose(F.silu(x) - F.silu(-x), x, rtol=2e-6))
        a, b = torch.eye(2)
        v = torch.tensor(list(itertools.product((-1.0, 1.0), repeat=2)))
        f = limited(v, (torch.stack((a, -a)) * 6, b, torch.tensor([1.0, -1.0]), 6.0))
        self.assertTrue(torch.allclose(f, v.prod(1), atol=1e-6))

    def test_bound(self):
        k, t = torch.eye(2)
        g = 6 * (k - 0.5 * t) / 0.5
        x = torch.tensor([[100.0, 0.0], [100.0, 1.0], [-100.0, 1.0], [1.0, 1.0]])
        r = response(x, (g, g - 6 * t, t))
        self.assertTrue(
            torch.allclose(r, torch.tensor([0.0, 1.0, 0.0, 1.0]), atol=0.005)
        )
        g4 = torch.stack([6 * k, -6 * k, 6 * (k - t), -6 * (k + t)])
        y = limited(x, (g4, k, torch.tensor([1.0, -1.0, -1.0, 1.0]), 6.0))
        self.assertEqual(float(y[0]), 0.0)

    def test_cube(self):
        q = labels(96)
        self.assertTrue(torch.equal(q["D"], q["E"] * q["P"]))
        for name, x in q.items():
            v = axes(x[:, None])
            self.assertEqual(v[name].item(), 1.0)
            self.assertEqual(sum(h.item() for h in v.values()), 1.0)
        mapping = {"cue": "P", "request": "request", "response": "observed"}
        for k, v in mapping.items():
            take = torch.arange(96) ^ MASKS[k]
            for key in mapping.values():
                self.assertTrue(
                    torch.equal(q[key][take], (-1 if key == v else 1) * q[key])
                )


class Fixtures(TestCase):
    def test_tokenization(self):
        for group in ("source", "dev"):
            for j in range(4):
                cs, ids, _ = panel("cube", group, j)
                self.assertEqual(len(validate(cs, ids)), 12)

    def test_pairing(self):
        p = []
        for c in confirmation("hold_logic"):
            x = Decision(
                c.uid,
                "hold_logic",
                c.family,
                c.group,
                int(bool(c.calls)),
                len(c.calls),
                bool(c.calls),
                "ok",
                "ok",
                "a",
                10,
            )
            p.append((x, x))
        self.assertEqual(alignment(p)[0]["both_usable"], 240)
        self.assertEqual(alignment(p)[0]["right_polarity"], 240)
        self.assertEqual(totals(p)["changed"], 0)
        self.assertEqual(uncertainty(p)["interval_pp"], [0.0, 0.0])

    def test_isolation(self):
        ids = [x.uid for k in PANELS for x in confirmation(k)]
        self.assertEqual(len(ids), 1380)
        self.assertEqual(len(set(ids)), 1380)
        tasks = specification()
        self.assertEqual(len(tasks), 200)
        self.assertEqual(identity(tasks), identity(specification()))

    def test_history(self):
        task = specification()[0]
        first = task.current(0)
        initial = identity([task])
        r = dict(
            uid=first.uid,
            malformed=False,
            truncated=False,
            status="args",
            response="ignored",
        )
        self.assertEqual(advance(task, 0, r, None), "0_args")
        self.assertEqual(identity([task]), initial)
        r.update(status="ok", response=first.answer())
        h = SimpleNamespace(_extract_tool_calls=lambda text: first.calls)
        self.assertIsNone(advance(task, 0, r, h))
        self.assertNotEqual(identity([task]), initial)
        self.assertEqual(task.chat[-1]["role"], "tool")
        self.assertEqual(len(specification()[0].chat), 1)


class IndependentReplay(TestCase):
    def test_bits(self):
        import numpy as np
        from .bitcheck import upper, nearest

        cases = np.array([0, 0x3F80, 0xBF80, 0x3F81, 0xBF81, 0x4100], dtype="<u2")
        self.assertTrue(np.array_equal(nearest(upper(cases)), cases))
        halfway = (cases.astype("<u4") << 16) + 0x8000
        answer = cases + (cases & 1)
        self.assertTrue(np.array_equal(nearest(halfway.view("<f4")), answer))
        self.assertTrue(np.array_equal(nearest((halfway - 1).view("<f4")), cases))
        self.assertTrue(np.array_equal(nearest((halfway + 1).view("<f4")), cases + 1))

    def test_sequential_rounding(self):
        import numpy as np
        from .bitcheck import update

        y = np.full((2, 3), 0x3F80, dtype="<u2")
        op = dict(row=0, column=1, height=2, width=1, scale=1.0)
        up = np.asarray([1 / 256, 1 / 128], dtype="<f4")
        right = np.ones(1, dtype="<f4")
        update(y, op, up, right)
        update(y, op, up, right)
        self.assertEqual(
            y.tolist(), [[0x3F80, 0x3F80, 0x3F80], [0x3F80, 0x3F82, 0x3F80]]
        )
