"""Synthetic ledger tests. Successful-only inputs and prereq coverage."""

from unittest import TestCase
from .covered import coverage


class CoverageTests(TestCase):
    def setUp(self):
        self.ids = ["x_prereq_a", "x_a", "x_b"]
        self.rows = [{"id": k, "result": [["ok"]]} for k in self.ids]

    def test_missing_prerequisite(self):
        x = coverage(self.ids, self.rows[1:])
        self.assertFalse(x["complete"])
        self.assertEqual(x["pending"], 1)
        self.assertEqual(x["scored_rows"], x["expected_scored"])

    def test_errors(self):
        for extra in (
            {"traceback": "failed"},
            {"traceback": "x", "result": ["unexpected"]},
            {},
        ):
            with self.assertRaises(ValueError):
                coverage(self.ids, [dict(id=self.ids[0], **extra)])

    def test_repeats(self):
        with self.assertRaises(AssertionError):
            coverage(self.ids, self.rows + self.rows[:1])
        with self.assertRaises(AssertionError):
            coverage(self.ids, [dict(id="other", result=[])])

    def test_order_independent(self):
        x = coverage(self.ids, reversed(self.rows))
        self.assertTrue(x["complete"])
        self.assertEqual(x["expected_scored"], 2)
        self.assertEqual(x, coverage(reversed(self.ids), self.rows))
