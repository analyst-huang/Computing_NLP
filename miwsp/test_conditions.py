"""Tests of factorial alignment, stimulus logic and causal transplant code."""

from unittest import TestCase
import torch
from .role import MOVES, role, clauses, factors, verify
from .role_gate import partitions, clause_sets
from .role_trace import swaps, report
from .four_path import H, decompose
from .stimuli import service, SPLIT
from .cube_gate import activation, form
from .argument_errors import align
from .separation import check_call


class Conditions(TestCase):
    def test_design(self):
        z = factors(384)
        x = torch.arange(384)
        for name, mask in MOVES.items():
            for k, f in (
                ("cue", "P"),
                ("tested", "L"),
                ("observed", "V"),
                ("proposed", "F"),
            ):
                self.assertTrue(
                    torch.equal(z[f][x ^ mask], (-1 if k == name else 1) * z[f])
                )
            self.assertTrue(
                torch.equal(
                    z["D"][x ^ mask], (1 if name == "proposed" else -1) * z["D"]
                )
            )
        for tag in ("source", "dev"):
            self.assertEqual(len(verify(tag)), 24)
            a = list(role(tag))
            for j, c in enumerate(a):
                self.assertEqual(bool(c.calls), bool(z["D"][j] > 0))
                self.assertEqual(
                    "unless" in c.messages[0]["content"].lower(), bool(z["P"][j] < 0)
                )
                if not c.calls:
                    continue
                self.assertNotEqual(c.calls, a[j ^ 8].calls)
                check_call(c.tools, c.calls[0])

    def test_partitions(self):
        z = factors(384)
        seen = []
        for s, k in partitions(384):
            self.assertTrue((z["P"][k] == s).all())
            self.assertTrue((z["E"][k[::2]] == s).all())
            self.assertTrue((z["E"][k[1::2]] == -s).all())
            self.assertEqual(float((z["E"][k] * z["foil"][k]).sum()), 0)
            seen.extend(k.tolist())
        self.assertEqual(sorted(seen), list(range(384)))

    def test_clauses(self):
        a = list(clauses())
        self.assertEqual(len(a), 384)
        seen = []
        for i, (s, k) in enumerate(clause_sets(len(a))):
            self.assertEqual(s, 1 - 2 * (i % 2))
            for j in k.tolist():
                c = a[j]
                self.assertEqual(bool(c.calls), j % 2 == 0)
                self.assertTrue(c.group.startswith(f"clause_{i}_"))
                if c.calls:
                    check_call(c.tools, c.calls[0])
                q = service(SPLIT["source"][j // 32])
                lookup = q.values[(j // 16) % 2]
                self.assertIn(lookup, c.messages[0]["content"])
                self.assertEqual(
                    lookup in c.messages[-1]["content"], (s > 0) == bool(c.calls)
                )
                seen.append(j)
        self.assertEqual(sorted(seen), list(range(384)))

    def test_transplant(self):
        z = factors(16)
        basis = torch.stack([z["P"] * 6, z["F"] * 3, z["V"] * 12, z["L"] / 8], dim=1)
        g = (basis @ H).bfloat16()
        u = z["E"][:, None].expand(-1, 4).bfloat16()
        self.assertTrue(torch.equal(decompose(g), basis))
        d = {name: (a, b) for name, a, b in swaps(g, u)}
        self.assertTrue(torch.equal(d["cue_E"][1], u))
        self.assertTrue(torch.equal(d["proposed_E"][1], u))
        self.assertTrue(torch.equal(d["observed_E"][1], -u))
        self.assertTrue(torch.equal(d["tested_E"][1], -u))
        self.assertTrue(torch.equal(d["zero_E"][1], torch.zeros_like(u)))
        self.assertTrue(torch.equal(d["cue_P"][1], u))
        self.assertTrue(torch.equal(decompose(d["cue_P"][0])[:, 0], -basis[:, 0]))
        self.assertTrue(torch.equal(decompose(d["cue_P"][0])[:, 1:], basis[:, 1:]))
        for k, mask in MOVES.items():
            j = torch.arange(16) ^ mask
            self.assertTrue(torch.equal(d[k + "_all"][0], g[j]))
            self.assertTrue(torch.equal(d[k + "_all"][1], u[j]))

    def test_foil_moment(self):
        z = factors(384)
        x = torch.stack([z["E"], z["P"], torch.ones(384), torch.zeros(384)], dim=1)
        y = activation(x, {"ideal": form(*torch.eye(4))}).flatten()
        self.assertTrue(torch.allclose(y, z["D"], atol=0.0001))

        def pred(v):
            return torch.stack([v, (v > 0).float() * 151657], 1)

        t = {
            "original": pred(z["foil_action"]),
            "edit": pred(y),
            "proposed_E": pred(y),
            "tested_E": pred(-y),
        }
        r = report(t, z)
        self.assertEqual(r["original"]["ok"], 192)
        self.assertEqual(r["edit"]["ok"], 384)
        self.assertEqual(r["edit"]["conflict"], 192)
        self.assertEqual(r["proposed_E"]["matches_donor_task"], 384)
        self.assertEqual(r["tested_E"]["matches_donor_task"], 384)

    def test_ordered_arguments(self):
        def call(value):
            return dict(name="f", arguments={"argument": value})

        expected = [call(2), call(8), call(12)]
        seen = [call(12), call(4), call(2)]
        pairs = list(align(seen, expected))
        self.assertEqual(sum(a == b for _, a, b in pairs), 2)


class Interference(TestCase):
    def test_constrained_projection(self):
        from .coupling import decouple, orthogonal

        generator = torch.Generator().manual_seed(3442)
        q = torch.randn(8, 64, generator=generator, dtype=torch.float64)
        r = torch.randn(2, 64, generator=generator, dtype=torch.float64)
        v = torch.randn(64, generator=generator, dtype=torch.float64)
        d = decouple(v, q, r).double()
        self.assertLess(float((q @ d).abs().max()), 2e-6)
        self.assertLess(float((r @ (v - d)).abs().max()), 2e-6)
        self.assertLess(float((r @ (v + d) - 2 * (r @ v)).abs().max()), 2e-6)
        z = orthogonal(v, q)
        self.assertLess(abs(float(z @ (v - z))), 1e-10)

    def test_shapley(self):
        from .late_gate import shapley

        # Main effects on branches 0 and 2, an interaction between
        # branches 2 and 4. The remaining branches are null players.
        outcomes = []
        for k in range(32):
            a, b, c = [float(bool(k & (1 << i))) for i in (0, 2, 4)]
            outcomes.append([9 + 4 * a + b - 10 * b * c, 12 + 6 * c])
        phi = shapley(torch.tensor(outcomes))
        self.assertTrue(
            torch.allclose(
                phi,
                torch.tensor(
                    [[4, 0], [0, 0], [-4, 0], [0, 0], [-5, 6]], dtype=torch.float64
                ),
            )
        )

    def test_factorial(self):
        from .factorial_edits import contrast

        x = torch.zeros(4, 3, 2)
        x[:, :, 1] = torch.tensor([[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 1]]) * 151657
        r = contrast(x, torch.tensor([False, False, True]))
        self.assertEqual(r["net_interaction"], -1)
        self.assertEqual(r["correct_in_each_arm"], {"0111": 1, "0011": 1, "1111": 1})
        self.assertEqual(r["count"], [1, 2, 3, 3])
