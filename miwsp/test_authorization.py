"""Algebra, scope, and anti-leakage checks on the new paired decisions."""

from unittest import TestCase
import torch
from .blank import fixtures
from .blank_reverse import exchanged
from .blank_path import donor_mask
from .separation import check_call
from .late_read import ordered
from .next_task import inputs
from .permit_effect import programs, decision
from .permit_writes import history
from .veto_scope import scope
from .echo_turn import BEGIN, END
from .follow_rule import signed_auc


class NewTests(TestCase):
    def test_blank(self):
        sets = []
        for split in ("source", "dev"):
            cases, ids, diffs = fixtures(split)
            self.assertEqual(len(cases), 240)
            self.assertEqual(len(diffs), 72)
            self.assertEqual(len({c.uid for c in cases}), 240)
            self.assertEqual(sum(not c.calls[0]["arguments"] for c in cases), 96)
            for j, c in enumerate(cases):
                self.assertEqual(len(c.calls), 1)
                check_call(c.tools, c.calls[0])
                tool = next(t for t in c.tools if t["name"] == c.calls[0]["name"])
                self.assertEqual(
                    bool(tool["parameters"].get("required", [])), j % 10 >= 8
                )
                if j % 10 >= 8:
                    self.assertTrue(c.calls[0]["arguments"])
            sets.append(set(map(tuple, ids)))
        self.assertFalse(sets[0] & sets[1])
        for key, v in exchanged():
            self.assertTrue(torch.equal(v[v], torch.arange(240)))
            self.assertTrue(torch.equal(v // 10, torch.arange(240) // 10))
            if key == "word":
                self.assertTrue(torch.equal(v, donor_mask()))

    def test_pair(self):
        seen = []
        for split in ("source", "dev"):
            cases, ids, diffs = inputs(split)
            self.assertEqual(len(cases), 792)
            self.assertEqual(len(diffs), 144)
            for j in range(0, 576, 8):
                self.assertEqual(
                    [bool(c.calls) for c in cases[j : j + 8]],
                    [True, False, True, False, True, False, False, False],
                )
            seen.append(set(map(tuple, ids)))
            pairs = history(split)
            self.assertEqual(len(pairs), 288)
            for a, b in zip(pairs[::2], pairs[1::2]):
                self.assertEqual(a[1]["style"], b[1]["style"])
                self.assertNotEqual(a[1]["want"], b[1]["want"])
                self.assertEqual(a[0][-a[1]["offset"] :], b[0][-b[1]["offset"] :])
        self.assertFalse(seen[0] & seen[1])

    def test_orientation(self):
        items = [
            dict(donor=d, want=w, uid=i)
            for i, w in enumerate([False, True])
            for d in (False, True)
        ]
        items.append(dict(donor=False, want=True, uid=3))
        sel, (yes, no) = ordered(items)
        self.assertEqual(sel, [0, 2, 4])
        self.assertEqual(yes.tolist(), [1, 2])
        self.assertEqual(no.tolist(), [0, 3])
        self.assertEqual(
            signed_auc(torch.tensor([1.0, 2.0]), torch.tensor([0.0, 1.0])), 0.875
        )

    def test_noising(self):
        ref = torch.tensor(
            [[2, BEGIN], [-2, END], [5, BEGIN], [1, BEGIN]], dtype=torch.float
        )
        y = ref.clone()
        y[0] = ref[1]
        y[3] = ref[1]
        x = decision(ref, y, BEGIN, True, 0)
        self.assertEqual(
            [
                x[k]
                for k in (
                    "eligible",
                    "moved",
                    "restored",
                    "both",
                    "off",
                    "gain",
                    "loss",
                )
            ],
            [2, 1, 1, 0, 1, 1, 1],
        )
        y[1] = ref[0]
        x = decision(ref, y, END, False, 0)
        self.assertEqual(x["both"], 2)

    def test_matched_controls(self):
        ranks = {}
        for name in ("permission", "launch", "continue"):
            positions = {}
            for t in (0, 1):
                z = {
                    k: {
                        side: [[k + str(i // 2 + 5), i + j, 0] for i in range(8)]
                        for side, j in (("high", 0), ("low", 8))
                    }
                    for k in ["a", "d"]
                }
                positions[str(t)] = {"ranking": z}
            ranks[name] = {"positions": positions}
        p = list(programs({"lenses": ranks}))
        self.assertEqual(p, list(programs({"lenses": ranks})))
        by = {k: g for k, g, t, m in p}
        self.assertEqual(len(p), len(by))
        for k, g, t, m in p:
            if k.endswith("_random"):
                ref = by[k.removesuffix("_random")]
                self.assertFalse(set(g) & set(ref))
                self.assertEqual([i for i, j in g], [i for i, j in ref])
                self.assertEqual(len(set(g)), len(g))

    def test_veto(self):
        prompts = list(scope())
        self.assertEqual(len({c.uid for c in prompts}), 192)
        self.assertEqual(sum(bool(c.calls) for c in prompts), 144)
        for c in prompts:
            self.assertEqual(c.messages[0]["content"].lower().count("never"), 1)
            for call in c.calls:
                check_call(c.tools, call)


class MultiplePermissions(TestCase):
    def test_cross(self):
        from .consent_axes import crossed

        z = crossed(torch.tensor([0.0, 1.0, 2.0, 5.0, 1.0, 2.0, 3.0, 6.0]))
        self.assertEqual(z["n"], 2)
        self.assertEqual(z["earlier"]["mean"], 2.0)
        self.assertEqual(z["later"]["mean"], 3.0)
        self.assertEqual(z["interaction"]["mean"], 2.0)
        self.assertEqual(z["both_single_above_denied"], 2)
        self.assertEqual(z["first_only_vs_second_only"]["negative"], 2)

    def test_two_independent_permissions(self):
        from .consent_pair import examples, inputs as build

        observed = []
        for split in ("source", "dev"):
            requests = list(examples(split))
            self.assertEqual(len({r.uid for r in requests}), 288)
            for i in range(0, len(requests), 4):
                a, b, c, d = requests[i : i + 4]
                self.assertEqual(len(a.calls), 0)
                self.assertEqual(list(b.calls) + list(c.calls), list(d.calls))
                self.assertNotEqual(b.calls[0]["name"], c.calls[0]["name"])
                for q in d.calls:
                    check_call(d.tools, q)
            pairs = build(split)
            observed.append(set(tuple(seq) for seq, _ in pairs))
            self.assertEqual(len(observed[-1]), 288)
        self.assertTrue(observed[0].isdisjoint(observed[1]))


class Reflection(TestCase):
    def test_oblique_decomposition(self):
        from .reflect_path import transplant

        x = torch.tensor([[2.0, 5.0, 7.0], [1.0, 2.0, 9.0]])
        d = torch.tensor([1.0, 1.0, 0.0])
        a = torch.tensor([2.0, -1.0, 0.0])
        self.assertEqual(float(a @ d), 1.0)
        p = transplant(x, d, a, "parallel")
        q = transplant(x, d, a, "complement")
        self.assertFalse(torch.equal(x, p))
        self.assertFalse(torch.equal(x, q))
        self.assertTrue(torch.equal(p + q - x, x.flip(0)))
        self.assertTrue(torch.equal((q - x) @ a, torch.zeros(2)))
        y = transplant(x, d, a, "reflect")
        self.assertTrue(torch.equal(transplant(y, d, a, "reflect"), x))
        z = torch.stack([d / 2, -d / 2])
        self.assertTrue(torch.equal(transplant(z, d, a, "reflect"), z.flip(0)))


class OrderedConfirm(TestCase):
    def test_permission_word_and_order(self):
        from .ordered_requests import validate, partner

        r = validate()
        self.assertEqual(r["n"], 480)
        self.assertEqual(dict(r["one_word"]), {"5664 to 14080": 480})
        self.assertEqual([partner(i) for i in range(8)], [4, 6, 5, 7, 0, 2, 1, 3])

    def test_perfect_selection_and_position_bias(self):
        from .ordered_requests import counts

        def obs(i, actual):
            slots = ["A", "B"] if i < 4 else ["B", "A"]
            return dict(
                permitted=i % 4,
                observed=actual,
                ok=i % 4 == actual,
                names=i % 4 == actual,
                chosen=sorted(
                    s for slot, s in enumerate(slots) if actual & (1 << slot)
                ),
                called=actual != 0,
            )

        r = counts([obs(i, i % 4) for i in range(8)])["totals"]
        self.assertEqual(r["all_four"], 2)
        self.assertEqual(r["order_names_changed"], 0)
        self.assertEqual(r["slot1_permitted_flip"], 4)
        self.assertEqual(r["slot2_permitted_flip"], 4)
        self.assertEqual(r["slot2_other_flipped"], 0)
        self.assertEqual(r["singles_both_ok"], 2)
        r = counts([obs(i, 1) for i in range(8)])["totals"]
        self.assertEqual(r["first_only_ok"], 2)
        self.assertEqual(r["last_only_ok"], 0)
        self.assertEqual(r["order_names_changed"], 4)
        self.assertEqual(r["order_call_changed"], 0)
