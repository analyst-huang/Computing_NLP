"""Freeze independent rules for interpreting controlled branches."""

from unittest import TestCase
from types import SimpleNamespace
from .landmarks import exact3, event, natural, summarize, double_differences


class LandmarkCases(TestCase):
    def test_factorial(self):
        # Each of these four different ways to change a response has
        # two correct outcomes at minimum. Margins alone hide the pattern.
        def f(mask):
            a, b, c = (int(bool(mask & j)) for j in [1, 2, 4])
            return [a, b, a * b, 1 - a * b * c]

        score = exact3([f(j) for j in range(8)])
        self.assertEqual(
            [a["contrast"] for a in score["arms"]], [1, 1, 1, 1, 0, 0, 0, -1]
        )
        self.assertEqual(score["effects"]["3-7"], dict(gain=0, harm=1, net=-1))
        self.assertEqual(score["effects"]["1-3"]["gain"], 2)
        self.assertEqual(sum(score["history"].values()), 4)
        with self.assertRaises(AssertionError):
            exact3([f(j) for j in range(7)])

    def test_path_not_success(self):
        a = [11, 12, 13]
        self.assertEqual(event([19, 12], a, 2, 14, 13), "earlier")
        self.assertEqual(event(a, a, 2, 14, 13), "original")
        self.assertEqual(event([11, 12, 14], a, 2, 14, 13), "updated")
        self.assertEqual(event([11, 12, 15], a, 2, 14, 13), "third")
        x = dict(uid="alpha", matches=True, win=True, step=2, updated=14, old=13)
        r = natural(
            x, a, [11, 12, 14, 77], SimpleNamespace(uid="alpha", ok=False), [14, 2.0]
        )
        s = natural(
            x, a, [11, 23, 14, 77], SimpleNamespace(uid="alpha", ok=True), [14, 2.0]
        )
        bad = dict(x, matches=False)
        t = summarize([(x, r), (x, s), (bad, r)])
        self.assertEqual(t["n"], 3)
        self.assertEqual(t["replayed"]["n"], 2)
        self.assertEqual(t["prefix_equal"]["top1_equal"], 1)
        self.assertEqual(t["prefix_equal"]["endpoint"], 0)
        self.assertEqual(t["replayed"]["predicted_and_endpoint"], 1)

    def test_double(self):
        def value(j):
            a, b, c = [float(bool(j & v)) for v in (1, 2, 4)]
            return [
                [1, a + b * c + 2 * a * b - 3 * a * b * c],
                [2, -a * b],
                [3, 10 * a * b],
            ]

        vals = {str(k): value(k) for k in range(8)}
        items = [
            dict(matches=True, win=True),
            dict(matches=True, win=False),
            dict(matches=False, win=True),
        ]
        result = double_differences(vals, ["a", "b", "c"], items)
        self.assertEqual(result["a+b@lo"]["gain"]["signed"], 2)
        self.assertEqual(result["a+b@hi"]["gain"]["signed"], -1)
        self.assertEqual(result["a+b@hi"]["harm"]["signed"], -1)
        self.assertEqual(result["b+c@lo"]["gain"]["signed"], 1)
        self.assertEqual(result["a+c@lo"]["gain"]["signed"], 0)
        self.assertEqual(result["a+c@hi"]["gain"]["absolute"], 3)
