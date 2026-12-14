"""Counterfactual identities, eligibility of Q writes, and actual call schemas."""

from unittest import TestCase
import torch
from .opaque import MOVES, positions, task, refs, metric
from .slot_circuit import role_mask
from .aim_edit import MASKS, regions
from .aim_screen import brief, metrics, examples, PANELS
from .aim_cells import difference
from .release_program import intervals, scramble
from .weights import Piece, patched
from .separation import check_call
from .purpose import fixture
from .test_methods import Small


class Names(TestCase):
    def test_permutations(self):
        names = {}
        for split in ("source", "dev"):
            for k in (0, 1):
                rows = list(task(split, k))
                a = positions(split, k)
                targets, other = refs(split, k)
                names[split, k] = set(targets.tolist())
                self.assertEqual(len(names[split, k]), 24)
                self.assertEqual(len(rows), 96)
                for j, c in enumerate(rows):
                    check_call(c.tools, c.calls[0])
                    self.assertEqual(len(c.tools), k + 2)
                    for label, n in MOVES.items():
                        active = bool(n & 1)
                        self.assertEqual(rows[j ^ n].calls == c.calls, not active)
                        self.assertEqual(
                            targets[j ^ n], other[j] if active else targets[j]
                        )
                for sub, n in (
                    ("query", 1),
                    ("names", 2),
                    ("descriptions", 2),
                    ("order", 4),
                ):
                    ids = role_mask(1000, len(rows), a, sub)
                    self.assertTrue(torch.all(ids.sum((1, 2, 3)) == n))
            self.assertEqual(names[split, 0], names[split, 1])
        self.assertFalse(names["source", 0] & names["dev", 1])

    def test_purpose(self):
        for split in ("source", "dev"):
            cs, ids, t = fixture(split, "goal")
            self.assertEqual(len(cs), 288)
            self.assertTrue(torch.equal(t[:, 0], torch.arange(288) % 3))
            self.assertEqual(len(set(map(tuple, ids))), 288)
            for j, c in enumerate(cs):
                check_call(c.tools, c.calls[0])
                self.assertEqual(len(c.messages), 1 if j % 12 < 3 else 3)
                self.assertEqual(len(c.calls[0]["arguments"]), 2 if j % 3 == 2 else 1)
        for p in PANELS:
            a = examples(p)
            self.assertEqual(len(a), len({x[0] for x in a}))

    def test_world_metrics(self):
        want = torch.tensor([1, 1, 2])
        foil = torch.tensor([2, 2, 1])
        logits = torch.tensor(
            [[1.0, 2.0, 0.0, -3.0], [1.0, 1.0, 5.0, 0.0], [1.0, 1.0, 2.0, 7.0]]
        )
        data = metric(logits[None], want, foil)[0]
        self.assertTrue(torch.equal(data[:, 1], torch.tensor([1.0, 0.0, 0.0])))
        self.assertTrue(torch.equal(data[:, 2], torch.tensor([0.0, 1.0, 0.0])))
        self.assertTrue(torch.equal(data[:, 0], torch.tensor([2.0, -4.0, 1.0])))
        m = metrics(logits, want)
        self.assertTrue(torch.equal(m[:, 0], data[:, 3]))
        self.assertTrue(torch.equal(m[:, 1], torch.tensor([1.0, -4.0, -5.0])))
        table = brief(m, m, [("a", "g", [], v, 2) for v in want.tolist()])
        self.assertEqual(table["all"]["ok"], 1)
        self.assertEqual(table["true_update"]["n"], 1)
        self.assertEqual(table["passive"]["update"], 1)

    def test_slices(self):
        for name, mask in MASKS.items():
            ids = [i for s in regions(mask) for i in range(s.start, s.stop)]
            self.assertEqual(ids, [128 * h + j for h in mask for j in range(128)])
        self.assertEqual(set(MASKS["rest"]) | set(MASKS["four"]), set(range(16)))

    def test_paired_update(self):
        p = Piece(
            "aimfoo_0_0",
            21,
            "q",
            torch.tensor([0.77, 0.36]),
            torch.tensor([3.0, 5.0, -1.0]),
            scale=0.3,
        )
        z = p.changed(label="aimfoo_1_0", read=torch.tensor([-1.0, 0.5, -3.0]))
        ops = [p, z]
        w = (torch.arange(6).view(2, 3).float() / 5).bfloat16()
        f = intervals(ops)
        self.assertEqual(len(f[p.target]), 1)
        self.assertTrue(
            torch.equal(
                patched(w, p.target, ops),
                patched(patched(w, p.target, [p]), p.target, [z]),
            )
        )
        self.assertEqual(intervals(scramble(Small({p.target: w}), ops, 17)), f)
        with self.assertRaises(AssertionError):
            intervals([p, p])
        with self.assertRaises(AssertionError):
            intervals([p, z, z])
        with self.assertRaises(AssertionError):
            intervals([z, p])
        with self.assertRaises(AssertionError):
            intervals([p, z.changed(column=1)])
        with self.assertRaises(AssertionError):
            intervals([p, z.changed(label="aimbar_1_0")])

    def test_cell_edges(self):
        gate = torch.arange(24).reshape(2, 3, 4).bfloat16()
        up = torch.flip(gate, [0, 1])
        z = gate * up
        ids = [0, 3]
        for j in (0, 1):
            self.assertTrue(
                torch.equal(
                    difference(gate, up, z, j, ids, "top"),
                    (z[1 - j, :, ids].float() - z[j, :, ids].float()),
                )
            )
            for kind, a, b in (("gate64", 1 - j, j), ("up64", j, 1 - j)):
                d = difference(gate, up, z, j, ids, kind)
                self.assertTrue(
                    torch.equal(
                        z[j, :, ids].float() + d,
                        (gate[a, :, ids] * up[b, :, ids]).float(),
                    )
                )
