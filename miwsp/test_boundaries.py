"""Test batch scoring and last-token transfer without loading a checkpoint."""

from unittest import TestCase
from types import SimpleNamespace
import torch
from torch import nn
from unittest.mock import patch
from .batch_calls import count_calls, onset
from .lead_read import Tail
from .fresh import batch_requests
from .confirm import setup


class BatchTests(TestCase):
    def test_independent(self):
        a, b, c = [{"name": "f", "arguments": {"id": i}} for i in range(3)]
        self.assertTrue(count_calls([a, b, c], [c, a], True)["partial"])
        self.assertFalse(count_calls([a, b, c], [c, a], False)["partial"])
        wrong = count_calls([a, b, c], [b, b], True)
        self.assertFalse(wrong["partial"])
        self.assertTrue(wrong["duplicate"])
        self.assertEqual(wrong["credited"], 1)
        self.assertEqual(wrong["missed"], 2)
        self.assertTrue(count_calls([a, b], [b, a], True)["all_correct"])
        self.assertFalse(count_calls([a, b], [], True)["partial"])
        self.assertFalse(count_calls([a, b], [b, a], False)["all_correct"])

    def test_branches(self):
        f = lambda a, b: onset(a, b, 5, 9)
        self.assertEqual(f([1, 5, 6, 5, 9], [1, 5, 9]), "earlier_1")
        self.assertEqual(f([1, 5, 9], [1, 5, 6, 5, 9]), "later_1")
        self.assertEqual(f([1, 5, 9], [2, 5, 9]), "other_after_0")
        self.assertEqual(f([1, 5, 9], [1, 5, 9]), "identical")
        self.assertEqual(f([1, 5], [1, 5, 9]), "prefix")
        self.assertEqual(f([1, 5, 6, 5, 6, 5, 9], [1, 5, 6, 5, 9]), "earlier_2")
        self.assertEqual(f([1, 5, 6, 7, 9], [1, 5, 6, 9]), "other_after_1")

    def test_layout(self):
        for i in range(20):
            data = list(batch_requests(setup(i)))
            self.assertEqual(len(data), 12)
            self.assertEqual(len({r.uid for r in data}), 12)
            for j, q in enumerate(data):
                self.assertEqual(q.calls[:2], data[j ^ 2].calls[:2])
                self.assertEqual(q.calls, data[j ^ 1].calls)
                self.assertEqual(len(q.calls), 3 if j & 2 else 2)

    def test_tail_factor(self):
        # The read intervention changes only the named units on the queried token.
        with torch.random.fork_rng(devices=[]), torch.inference_mode(), patch(
            "miwsp.lead_read.CELLS", (2, 0)
        ):
            torch.manual_seed(8431)
            linear = lambda n, m: nn.Linear(n, m, bias=False, dtype=torch.bfloat16)
            head = linear(5, 12)
            mlp = SimpleNamespace(
                gate_proj=linear(5, 7),
                up_proj=linear(5, 7),
                down_proj=linear(7, 5),
                act_fn=nn.SiLU(),
            )
            block = SimpleNamespace(mlp=mlp, post_attention_layernorm=nn.Identity())
            model = SimpleNamespace(
                lm_head=head, model=SimpleNamespace(layers=[block], norm=nn.Identity())
            )
            original = mlp.gate_proj.weight.clone()
            original[[2, 0]] = -original[[2, 0]]
            h = torch.randn(4, 9, 5, dtype=torch.bfloat16)
            z = Tail(model, original).measure(h)
            previous = h + mlp.down_proj(
                mlp.act_fn(nn.functional.linear(h, original)) * mlp.up_proj(h)
            )
            active = h + mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h))
            self.assertTrue(torch.equal(z.evaluate(), head(active[:, -1:])[:, 0]))
            self.assertTrue(torch.equal(z.evaluate(z.g0), head(previous[:, -1:])[:, 0]))
            self.assertTrue(
                torch.equal(z.evaluate(z.g0.float() + z.delta), z.evaluate())
            )


class RequestAuditTests(TestCase):
    def test_extra_and_wrong_writes(self):
        from .action_cost import roles, measure

        s = setup(1)
        roles_ = roles(s.tools)
        cases = [s.fetch(), s.set(s.values[1])]
        clean = measure(roles_, cases, cases[::-1])
        self.assertFalse(clean["write_extra"] or clean["write_missing"])
        val = measure(roles_, cases, [s.set(s.values[0])])
        self.assertTrue(
            val["write_same_names_wrong_args"]
            and val["write_missing"]
            and val["write_extra"]
        )
        self.assertFalse(val["write_unasked"])
        dup = measure(roles_, [s.mark()], [s.mark(), s.mark()])
        self.assertTrue(
            dup["write_extra"] and dup["mark_repeated"] and dup["mark_additional_name"]
        )
        self.assertFalse(dup["write_missing"])
        mark = measure(roles_, [s.fetch()], [s.fetch(), s.mark()])
        self.assertTrue(mark["write_unasked"] and mark["mark_extra"])
        none = measure(roles_, [s.mark()], [s.fetch(), {"name": "unknown"}])
        self.assertTrue(
            none["write_absent"] and none["unknown"] and none["write_missing_name"]
        )
