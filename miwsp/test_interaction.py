"""Small, data-independent checks for factorial and delayed interventions."""

from unittest import TestCase
from .common import torch
from .literal_modes import basis, analyze
from .literal_neighbors import examples, TYPES
from .role import factors, role
from .carrier_interaction import compare, derivatives
from .offset_cause import factors_at
from .argument_audit import compare as different, align, classify
from .echo_guard import variants


class FactorTest(TestCase):
    def test_balance_and_scale(self):
        z = basis()
        w = factors(16)
        self.assertTrue(torch.equal(w["D"], z["LVP"]))
        self.assertTrue(torch.equal(w["foil"], z["VF"]))
        x = torch.cat([z["LV"] * 3 + z["mean"] * 5, z["LV"] * 3 - z["P"]])
        r = analyze(x, "LV")
        self.assertEqual(r["wrong"], 8)
        self.assertEqual(r["drops"]["mean"]["errors"], 0)
        self.assertEqual(r["power"]["mean"]["square"], 12.5)
        self.assertEqual(r["mu"], 3)

    def test_exchange(self):
        z = basis()
        y = (z["P"] * 2 - z["L"] + 1)[:, None].repeat(1, 4).bfloat16()
        other = (z["LV"] * 3 + z["P"] + z["mean"])[:, None].repeat(1, 4).bfloat16()
        edits = dict(factors_at(y, other))
        self.assertTrue(torch.equal(edits["swap"], other))
        self.assertTrue(torch.equal(edits["self"], y))
        self.assertEqual(int(edits["remove_main"].count_nonzero()), 0)
        delta = edits["swap"].float() - edits["self"]
        for k in ("main", "offset", "agreement"):
            a = edits["transmit_" + k]
            b = edits["complement_" + k]
            self.assertTrue(torch.equal(a + b - 2 * y.float(), delta))
        self.assertTrue(torch.equal(edits["transmit_main"][:, 0], z["P"] + 1))

    def test_interaction(self):
        s = torch.arange(8)
        a = s & 1
        b = (s >> 1) & 1
        c = (s >> 2) & 1
        x = (4 + 3 * a + 2 * b + c + 7 * a * b - c * a - 5 * a * b * c).double()
        t = derivatives(x[:, None])
        self.assertEqual(t[:, 0].tolist(), [4, 3, 2, 7, 1, -1, 0, -5])
        y = torch.stack([x, -x], 1)
        r = compare(y, ["a", "b", "c"])["mobius"]["a+b+c"]
        self.assertEqual((r["mean"], r["mean_abs"]), (0.0, 5.0))
        with self.assertRaises(AssertionError):
            derivatives(y[:6])

    def test_moving_background(self):
        # A switch can reverse a measured effect with *zero* average
        # interaction if problem signs disagree.
        y = torch.tensor([[0, 0], [2, -2], [2, -2], [-1, 1]], dtype=torch.float64)
        r = compare(y, ["K", "V"])
        self.assertEqual(r["marginal"]["K"]["opposite"], 2)
        self.assertEqual(r["mobius"]["K+V"]["mean"], 0.0)
        self.assertEqual(r["mobius"]["K+V"]["mean_abs"], 5.0)

    def test_variants(self):
        names = set()
        for full, n in ((False, 18), (True, 36)):
            items = list(variants(full))
            self.assertEqual(len(items), n)
            for label, kind, coef, mode in items:
                self.assertNotIn(label, names)
                names.add(label)
                self.assertIn(coef, (0.5, 1.0, 2.0))
                self.assertIn(mode, ("high", "sharp"))

    def test_synthetic_only(self):
        src = list(role("source"))
        ids = set(c.uid for c in src)
        for kind in TYPES:
            cs = list(examples(kind))
            self.assertEqual(len(cs), 384)
            for orig, c in zip(src, cs, strict=True):
                self.assertEqual(orig.family, c.family)
                self.assertEqual(bool(orig.calls), bool(c.calls))
                self.assertNotIn(c.uid, ids)
                ids.add(c.uid)
                self.assertNotEqual(c.messages, orig.messages)
                for item in c.calls:
                    self.assertIn(item["name"], [t["name"] for t in c.tools])

    def test_argument_pairing(self):
        def call(a):
            return dict(name="repeat", arguments=dict(which=a))

        required = [call("a"), call("b")]
        actual = [call("b"), call("a")]
        actual[0]["arguments"]["extra"] = 1
        (_, a, b), (_, p, q) = align(required, actual)
        self.assertEqual(different(a, b), ([], [], []))
        self.assertEqual(different(p, q), ([], ["extra"], []))
        self.assertEqual(classify(1, 1.0), "number_rendering")
        self.assertEqual(classify(True, 1), "type")
        self.assertEqual(classify("ab c", "abc"), "punctuation")
        self.assertEqual(different({"x": 2}, {"x": 2.0}), ([], [], ["x"]))
