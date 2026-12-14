"""Synthetic algebra and integrity tests for follow-up operations."""

from unittest import TestCase
from tempfile import TemporaryDirectory
from pathlib import Path
import torch
from .geometry import conditional, many
from .gate_edit import reciprocal
from .cube_gate import form, activation, by_polarity
from .cube_read import labels
from .factorial import MASKS
from .read_link import transmitted
from .stimuli import panel
from .fresh import external, keys, query, cases
from .package import bundle
from .separation import check_call
from wsp.external import split


class Mechanics(TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(192452)

    def draw(self, *shape):
        return torch.randn(*shape, generator=self.g)

    def test_projection(self):
        v = self.draw(32, 32).double()
        b = torch.linalg.qr(v)[0]
        vals = torch.arange(32, 0, -1).double()
        x = self.draw(5, 32)
        z = self.draw(6, 32)
        spec = (vals, b)
        for mode in ("raw", "cut7", "soft6"):
            d = many(list(x), list(z), spec, mode)
            self.assertLess((d @ z.T).abs().max(), 1e-5)
            self.assertLess(((d * x).sum(-1) - 1).abs().max(), 1e-5)
            one = conditional(x[2], list(z), spec, mode)
            self.assertTrue(torch.allclose(one, d[2], atol=1e-6))
        c = (b.T * vals) @ b + vals[6] * torch.eye(32)
        wanted = torch.linalg.solve(c, x[0].double())
        expected = wanted / (x[0].double() @ wanted)
        self.assertTrue(
            torch.allclose(
                conditional(x[0], [], spec, "soft6"), expected.float(), atol=1e-6
            )
        )

    def test_links(self):
        A = self.draw(48, 9)
        x = self.draw(48)
        protect = self.draw(14, 48)
        v = reciprocal(A, x, list(protect))
        self.assertLess((protect @ v).abs().max(), 1e-5)
        for k in (-1, 0.5, 1):
            self.assertTrue(
                torch.allclose(A.T @ (x + v * k), (A.T @ x) * (1 + k), atol=5e-6)
            )
        q = torch.linalg.qr(A)[0]
        self.assertTrue(torch.allclose(reciprocal(A, x, []), q @ (q.T @ x), atol=1e-6))

    def test_signs(self):
        signals = labels(24)
        x = torch.stack(
            [signals["E"], signals["P"], torch.ones(24), torch.zeros(24)], 1
        )
        a, b, c, d = torch.eye(4)
        tbl = {"plain": form(a, b, c, d, False), "bounded": form(a, b, c, d, True)}
        self.assertTrue(
            torch.allclose(activation(x, tbl), signals["D"][:, None], atol=1e-6)
        )
        y = x.clone()
        y[:, 2] = 0
        self.assertLess(activation(y, tbl)[:, 1].abs().max(), 1e-6)
        idx = torch.arange(len(x))
        for key in ("cue", "response", "request"):
            self.assertTrue(torch.equal(signals["D"][idx ^ MASKS[key]], -signals["D"]))
        for key in ("both_literals", "cue_response", "cue_request"):
            self.assertTrue(torch.equal(signals["D"][idx ^ MASKS[key]], signals["D"]))
        grouped = by_polarity(torch.nn.functional.pad(x, (0, 2044)))
        for sign, z in zip((1, -1), grouped):
            self.assertTrue((z[:, 1] == sign).all())
            self.assertTrue((z[::2, 0] == sign).all())

    def test_components(self):
        x = self.draw(26, 128)
        u = self.draw(128)
        z = transmitted(x, u)
        self.assertTrue(
            torch.allclose(z["parallel"] + z["rest"] - x, z["whole"], atol=1e-6)
        )
        self.assertLess(((z["rotated"] - x) @ u).abs().max(), 5e-6)

    def test_external(self):
        d, t = split()
        a = external()
        new, known = a["xnew"], a["xfamiliar"]
        self.assertEqual([len(new), len(known)], [244, 480])
        self.assertFalse(keys(new) & keys(d))
        other = {query(c) for c in d + t}
        self.assertFalse({query(c) for c in new + known} & other)
        for c in cases("hold_fields"):
            for call in c.calls:
                check_call(c.tools, call)

    def test_archive(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "t.zip"
            t = {"notes.txt": b"test"}
            self.assertEqual(bundle(p, t), bundle(p, t))
            with self.assertRaises(FileExistsError):
                bundle(p, {"notes.txt": b"changed"})

    def test_paired_fields(self):
        for role in ("source", "dev"):
            for j in (0, 1):
                a, ids, edits = panel("field", role, j)
                self.assertEqual(len(a), 48)
                for k in range(24):
                    self.assertEqual(
                        sum(
                            u != v
                            for u, v in zip(ids[2 * k], ids[2 * k + 1], strict=True)
                        ),
                        1,
                    )
                    self.assertEqual(len(a[2 * k].calls[0]["arguments"]), 1)
                    self.assertEqual(len(a[2 * k + 1].calls[0]["arguments"]), 2)
