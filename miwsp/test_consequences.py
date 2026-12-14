"""Location-specific controls for reads and behavioral comparisons."""

from unittest import TestCase
from types import SimpleNamespace
import torch
from .role_trace import bank_swaps
from .aim_delivery import arms, patch
from .behavior import coupled, change_tool
from .free import cases
from .fresh import targets, literals
from .confirm import N, setup
from .separation import check_call
from .echo_turn import report, summarize, BEGIN, END


class Consequences(TestCase):
    def test_follow(self):
        xs = cases("hold_follow")
        self.assertEqual(len(xs), N * 24)
        self.assertEqual(len({c.uid for c in xs}), len(xs))
        results = []
        for j, c in enumerate(xs):
            for call in c.calls:
                check_call(c.tools, call)
            self.assertEqual(c.calls, xs[j ^ 1].calls)
            self.assertEqual(c.calls, xs[j ^ 4].calls)
            self.assertNotEqual(bool(c.calls), bool(xs[j ^ 2].calls))
            self.assertEqual(c.messages[0], xs[j ^ 1].messages[0])
            self.assertNotEqual(c.messages[-1], xs[j ^ 1].messages[-1])
            self.assertEqual(c.messages[-1], xs[j ^ 2].messages[-1])
            results.append(
                SimpleNamespace(
                    family=c.family,
                    required=len(c.calls),
                    received=len(c.calls),
                    ok=True,
                )
            )
        p = coupled(results, "hold_follow")
        self.assertEqual(p["irrelevant_result"]["calls_flipped"], 0)
        self.assertEqual(p["authorization"]["both_strict"], 240)

    def test_banks(self):
        a = torch.arange(16 * 8).view(16, 8).bfloat16()
        b = a + 1
        sets = {k: (u, v) for k, u, v in bank_swaps(a, b)}
        for label, z in [("left", slice(None, 4)), ("right", slice(4, None))]:
            name = label + "_zero_E"
            self.assertEqual(int((sets[name][1] == 0).sum()), 64)
            self.assertEqual(int((sets[name][1][:, z] == 0).sum()), 64)
        self.assertEqual(int((sets["zero_E"][1] == 0).sum()), 128)
        self.assertTrue(torch.equal(sets["proposed_E"][1], b[torch.arange(16) ^ 8]))
        self.assertTrue(torch.equal(sets["self"][0], a))

    def test_patch(self):
        original = torch.zeros(4, 11, 2048, dtype=torch.bfloat16)
        moved = torch.ones_like(original)
        for key, clean, keep in arms():
            r = patch(original, moved, clean, keep)
            self.assertEqual(
                int(r[:, :-1].sum(dtype=torch.float32)),
                0 if clean else original[:, :-1].numel(),
            )
            self.assertEqual(
                int(r[:, -1].sum(dtype=torch.float32)), 4 * 128 * len(keep)
            )
            for j in range(16):
                self.assertTrue(
                    (r[:, -1, j * 128 : (j + 1) * 128] == int(j in keep)).all()
                )
        self.assertEqual(int(original.sum()), 0)
        self.assertTrue(moved.eq(1).all())

    def test_contrasts(self):
        for panel in ("role", "hold_role"):
            xs = cases(panel)
            data = [
                SimpleNamespace(
                    family=c.family,
                    required=len(c.calls),
                    received=len(c.calls),
                    ok=True,
                )
                for c in xs
            ]
            contrast = coupled(data, panel)
            for k, d in contrast.items():
                self.assertEqual(d["both_strict"], len(data) // 2)
                self.assertEqual(
                    d["calls_flipped"], len(data) // 2 if k != "proposed" else 0
                )
            for c in xs:
                change = change_tool(c)
                if c.calls:
                    self.assertEqual(c.calls[0]["name"], change)
        for i in range(N):
            t = setup(i)
            a = list(literals(t))
            b = list(targets(t))
            self.assertEqual(len(a), 16)
            self.assertEqual(len(b), 12)
            self.assertEqual(len(set(c.uid for c in a + b)), 28)
            for j, c in enumerate(a):
                self.assertEqual(c.messages[0], a[j ^ 2].messages[0])
                self.assertEqual(c.messages[-1], a[j ^ 4].messages[-1])
                self.assertEqual(bool(c.calls), bool(a[j ^ 4].calls))
                if c.calls:
                    self.assertNotEqual(c.calls, a[j ^ 4].calls)
            for c in b:
                check_call(c.tools, c.calls[0])

    def test_memory_metric(self):
        g = torch.zeros(4, 152000)
        go = torch.tensor([True, False, True, False])
        g[go, BEGIN] = 9
        g[~go, END] = 5
        for tag in (BEGIN, END):
            a = summarize(g, tag, go)
            z = report(
                dict(
                    base=a,
                    swap=a[torch.arange(4) ^ 1] * torch.tensor([1.0, 1.0, -1.0, 1.0])
                    + torch.tensor([0.0, 0.0, 1.0, 0.0]),
                ),
                tag,
            )
            self.assertEqual(z["base"]["correct"], 4)
            self.assertEqual(z["swap"]["correct"], 0)
