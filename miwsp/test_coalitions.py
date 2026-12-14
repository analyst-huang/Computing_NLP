from unittest import TestCase
import numpy as np
from .coalitions import describe, minimal, robust


class Test(TestCase):
    def test_gate(self):
        x = describe([7, 7, 8, 8] * 4, 7, 8)
        self.assertEqual(x["single_switch"], 1)
        self.assertEqual(x["insert"]["minimal"], [2])
        self.assertEqual(x["delete"]["robust"], [2])

    def test_other(self):
        x = describe([7, 8, 9, 8], 7, 8)
        self.assertIsNone(x["single_switch"])
        self.assertEqual(x["insert"]["minimal"], [1])
        self.assertEqual(x["delete"]["minimal"], [3])

    def test_rescue(self):
        v = [0, 1, 0, 0, 0, 1, 1, 1]
        x = describe(v, 0, 1)
        self.assertEqual(x["insert"]["minimal"], [1, 6])
        self.assertEqual(x["insert"]["robust"], [5, 6])
        self.assertEqual(x["insert"]["reversal"], [0, 1, 0])

    def test_brute_force(self):
        for table in range(256):
            t = [bool(table & (1 << p)) for p in range(8)]
            expected = [all(t[k] for k in range(8) if (k & q) == q) for q in range(8)]
            np.testing.assert_array_equal(robust(t), expected)
            self.assertEqual(
                minimal(t),
                [
                    q
                    for q in range(8)
                    if t[q]
                    and not any(t[k] for k in range(8) if k != q and (k & q) == k)
                ],
            )
