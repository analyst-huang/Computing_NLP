"""Check the bookkeeping of the projected edges and of common coverage.

No model, benchmark manifest, example or output is read by these tests.
"""

from unittest import TestCase
from copy import deepcopy
from .common import torch
from .direct_wires import shifts, center, SELECT, EXTRA
from .offset_writers import rank, centered, sum_rows
from .dialog_pairs import common
from .role import MOVES, factors


class DirectTests(TestCase):
    def test_decompose(self):
        e = factors(384)["E"][:, None]
        u = torch.arange(384)[:, None] // 16
        h = e * 3.0 + u % 12
        t = e * 2.0 - (u % 12) * 0.5
        y = h + t
        r = rank(torch.cat([h, t], 1), y)
        self.assertTrue(torch.allclose(r["offset"], torch.tensor([2.0, -1.0])))
        self.assertTrue(torch.allclose(r["agreement"], torch.tensor([0.6, 0.4])))
        self.assertTrue(
            torch.equal(
                center(y.expand(-1, 4))[:, 0], ((u % 12) * 0.5 - 2.75).flatten()
            )
        )
        self.assertTrue(
            torch.equal(
                centered(sum_rows(y, "mean")).flatten(),
                ((torch.arange(24) % 12) * 0.5 - 2.75),
            )
        )

    def test_direct(self):
        n = 384
        rng = torch.Generator().manual_seed(1947)
        raw = {
            k: torch.rand(n, 4, generator=rng) for k in [*SELECT, *EXTRA, "embedding"]
        }
        raw["inv"] = 1 + torch.arange(n).float() / 200
        raw["actual"] = (
            sum(raw[k] for k in ("heads", "mlp", "embedding")) * raw["inv"][:, None]
        )
        q = dict(shifts(raw))
        i = torch.arange(n) ^ MOVES["observed"]
        self.assertTrue(torch.equal(q["self"], q["sum"]))
        self.assertTrue(torch.equal(q["observed_all"], raw["actual"][i]))
        self.assertFalse(torch.equal(q["observed_sum"], q["observed_all"]))
        ix = raw["inv"][:, None]
        self.assertTrue(
            torch.allclose(q["observed_sum"], q["observed_all"] / ix[i] * ix)
        )
        for key in SELECT + EXTRA:
            self.assertTrue(
                torch.allclose(q["center_" + key] + q["reverse_" + key], 2 * q["self"])
            )
            self.assertTrue(
                torch.allclose(q["restore_" + key][i], q["observed_" + key])
            )
            if "except_" + key in q:
                self.assertTrue(
                    torch.allclose(
                        q["except_" + key] - q["no_offset"] + q["center_" + key],
                        q["self"],
                        atol=1e-6,
                    )
                )

    def test_overlap(self):
        groups = {"multi": ["one", "two"], "memory": ["other"]}
        p = {
            name: dict(
                manifest_sha256=name,
                expected=9,
                expected_scored=7,
                complete=True,
                pending=0,
            )
            for name in ["one", "two", "other"]
        }
        q = deepcopy(p)
        s = dict(pending=1, complete=False)
        p["one"].update(s)
        q["other"].update(s)
        self.assertEqual(common(p, q, groups), {"multi": ["two"], "memory": []})
        q["other"].update(complete=True)
        with self.assertRaises(AssertionError):
            common(p, q, groups)
        q["other"].update(s, manifest_sha256="incorrect")
        with self.assertRaises(AssertionError):
            common(p, q, groups)
        q.pop("one")
        with self.assertRaises(AssertionError):
            common(p, q, groups)


class CrossTerms(TestCase):
    def test_aliased_interaction(self):
        from .cross_terms import which, components

        a = which()
        sign = factors(16)
        l = sign["L"][a][:, :, None, None, None]
        v = sign["V"][a][:, None, :, None, None]
        h = sign["E"][a][:, None, None, :, None]
        c = components(2 * l * v + 5 * h + v + l * h + 1)
        self.assertEqual(len(c), 16)
        self.assertEqual(c["L_Q+V_K"].mean().item(), 2)
        self.assertEqual(c["LV_H"].mean().item(), 5)
        self.assertEqual(sum(c.values()).mean().item(), 7)
        for name, x in c.items():
            if name not in ("L_Q+V_K", "LV_H"):
                self.assertEqual(x.abs().max().item(), 0)

    def test_source_spans(self):
        from .cross_terms import (
            direct,
            diagonal,
            components,
            which,
            interval,
            repeat_kv,
        )

        g = torch.Generator().manual_seed(1138)
        q, k, v, w = [
            torch.randn(s, generator=g)
            for s in ((16, 16, 1, 128), (16, 8, 18, 128), (16, 8, 18, 128), (16, 128))
        ]
        y, a, r = direct(q, k, v, w)
        z = components(y)
        raw = torch.nn.functional.scaled_dot_product_attention(
            q, repeat_kv(k, 2), repeat_kv(v, 2)
        )
        actual = torch.einsum("bhtd,hd->bh", raw, w)[which()]
        self.assertTrue(torch.allclose(diagonal(y), actual, atol=2e-5, rtol=1e-4))
        b = interval(a, r, 1.0, dict(tested=3, observed=14))
        for key in z:
            self.assertTrue(
                torch.allclose(z[key], sum(item[key] for item in b.values()), atol=5e-6)
            )


class Products(TestCase):
    def test_cross_gate(self):
        from .unit_split import parts, coefficient
        from .value_swap import intervention

        f = factors(16)
        x = f["L"][:, None, None].bfloat16()
        v = f["V"][:, None, None].bfloat16()
        g = x * 2
        raw = torch.nn.functional.silu(g) * v
        z = parts(g, v, raw)
        self.assertTrue(torch.equal(sum(z.values()), coefficient(raw.float())))
        self.assertGreater(z["L_gate_V_up"].mean(), 0.99)
        self.assertEqual(z["V_gate_L_up"].count_nonzero(), 0)
        w = parts(g + v, x * 0 + 1, torch.nn.functional.silu(g + v))
        self.assertGreater(float(w["new_in_gate"].mean()), 0.25)
        self.assertEqual(int(w["from_gate"].count_nonzero()), 0)
        a = (x * v + v + x).expand(16, 5, 8).clone()
        q = intervention(a, "remove", "result", 3)
        self.assertTrue(torch.equal(q[:, 3:4], (x + v).expand(16, 1, 8)))
        self.assertTrue(torch.equal(q[:, :3], a[:, :3]))
        self.assertTrue(torch.equal(q[:, 4:], a[:, 4:]))
