"""Local algebra, integrity and pairing checks for the diagnostics after freeze."""

from unittest import TestCase
from .common import torch
from . import receipt, rephrase, repeat_binding as rb, repeat_channels as rc
from .receipt_path import carry
from .intrusion import signal
from .repeat_suffix import report


class Donor(TestCase):
    def test_rephrase(self):
        self.assertEqual(len(set(rephrase.actions())), 82)
        ids = list(range(480))
        reverse = {"result", "next_result", "previous_result", "flip_cue"}
        for axis in rephrase.AXES:
            swaps = [rephrase.donor(i, axis) for i in ids]
            self.assertEqual(sorted(swaps), ids)
            for i, j in enumerate(swaps):
                old = rephrase.identity(i)
                new = rephrase.identity(j)
                self.assertEqual(old[0], new[0])
                self.assertEqual(old[-1] != new[-1], axis in reverse)
                if axis == "next":
                    self.assertEqual(rephrase.donor(j, "previous"), i)

    def test_gate(self):
        g = torch.arange(32, dtype=torch.bfloat16).view(4, 8)
        u = g + 64
        n, y = g.flip((0, 1)), u.flip((0, 1))
        a, b = rephrase.move(g, u, n, y, "where")
        self.assertTrue(torch.equal(b, u))
        self.assertTrue(
            torch.equal(rephrase.code(a)[:, :, [0, 3]], rephrase.code(g)[:, :, [0, 3]])
        )
        self.assertTrue(
            torch.equal(rephrase.code(a)[:, :, [1, 2]], rephrase.code(n)[:, :, [1, 2]])
        )
        for key in (
            "all",
            "A",
            "B",
            "E",
            "P",
            "EP",
            "where",
            "gate",
            "width",
            "offset",
        ):
            a, b = rephrase.move(g, u, g, u, key)
            self.assertTrue(torch.equal(a, g) and torch.equal(b, u))

    def test_receipts(self):
        cases, seqs, items = receipt.fixtures()
        self.assertEqual(len(cases), 240)
        self.assertEqual(sum(bool(c.calls) for c in cases), 80)
        self.assertEqual(
            receipt.signature(seqs, items),
            "eb98736e2e8d9fee56479254f50db5ac4f0285d4f2fd3a5d0dabc7ffd424993a",
        )
        for i, t in enumerate(items):
            for axis in ("receipt", "instruction"):
                k = axis + "_peer"
                j = t[k]
                if j is None:
                    self.assertEqual((axis, t["inst"]), ("instruction", "plain"))
                    continue
                self.assertEqual(items[j][k], i)
                self.assertEqual(cases[i].tools, cases[j].tools)
                self.assertEqual(items[j]["family"], t["family"])
                self.assertEqual(
                    cases[i].calls != cases[j].calls, axis == "instruction"
                )
                self.assertEqual(items[j][axis + "_word"], t[axis + "_word"])

    def test_two_reads(self):
        g = torch.arange(8, dtype=torch.bfloat16).view(4, 2)
        u = g + 64
        o = (None, None, g, u)
        d = (None, None, 2 * g.flip((0, 1)), u.flip((0, 1)))
        a = signal(g.float(), u.float())
        b = signal(d[2].float(), d[3].float())
        for mask in range(8):
            v = carry(o, d, mask)
            axes = signal(v[2].float(), v[3].float())
            for j in range(3):
                self.assertTrue(
                    torch.equal(axes[:, j], (b if mask & (1 << j) else a)[:, j])
                )


class Source(TestCase):
    def test_binding(self):
        d = rb.fixtures()
        self.assertEqual(
            rb.store(d),
            "0607d1ae0c5d44581bf5b16369255bff18e23ff5171585f557c486f9293310ad",
        )
        self.assertEqual(sum(r["natural_prefix"] for r in d), 15)
        for sample in d:
            self.assertEqual(sample["repeated"], sample["natural_prefix"])
            seqs = [x[:] for x in sample["seqs"]]
            seqs[1][0] += 1
            with self.assertRaises(AssertionError):
                rb.align(seqs, sample["tokens"])

    def test_sign(self):
        # 6 minus 1 logit. User contributes ten units, previous call two.
        x = torch.tensor([0.0, 2.0, 10.0, 12.0])
        for name, mask in rb.SOURCES.items():
            shifted = x[torch.arange(4) ^ mask]
            aim = 10 if name == "user" else 2
            self.assertEqual(float(rb.toward(shifted, x, mask)), aim)
            self.assertEqual(float(rb.avg_signed(x, mask)), aim)
            self.assertEqual(float(rb.toward(x, x, mask)), 0)

    def test_projection(self):
        a = torch.zeros((4, 128))
        b = torch.zeros_like(a)
        b[:, 0] = 3
        b[:, 1] = 4
        e = torch.zeros(128)
        e[0] = 1
        u, v, f = rc.partition(a, b, e)
        self.assertTrue(torch.equal(u + v, b))
        self.assertTrue(torch.equal(f, torch.full_like(f, 0.6)))
        self.assertTrue(torch.equal(v @ e, torch.zeros(4)))

    def test_tails(self):
        tags = [
            dict(uid="id", group="action", repeat_write=True, issued=True, asked=False)
        ]

        def run(changes):
            r = dict(
                n=8,
                different=changes,
                end_mismatch=7 in changes,
                body_mismatch=sum(0 < k < 7 for k in changes),
            )
            return report(tags, {"old": {"id": r}})["unasked"]["old"]

        x = run([0])
        y = run([7])
        z = run([0, 4])
        self.assertEqual(x["only_first"], 1)
        self.assertEqual(x["same_after_first"], 1)
        self.assertEqual(y["same_body"], 1)
        self.assertEqual(y["final_diff"], 1)
        self.assertEqual(y["same_after_first"], 0)
        self.assertEqual(z["only_first"], 0)
        self.assertEqual(z["same_body"], 0)
        self.assertEqual(z["tail_diff"], 1)
        self.assertEqual(run([])["same_all"], 1)
