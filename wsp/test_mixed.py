"""Operational tests of staggered recovery. No benchmark input."""

from unittest import TestCase
from .mixed import progress, stalled
from .completion import done


class Mixed(TestCase):
    def test_independent(self):
        error = "Traceback (most recent call last):\n...\nKeyError: 'arguments'\n"
        turn = "DONE 1 4 multi_turn_base_5\n"
        mem = "DONE 2 4 memory_kv_4\n"
        first = "DONE 1 2 memory_kv_5\n"
        self.assertEqual(progress(turn + mem + error + first + error), [(1, 1), (0, 1)])
        self.assertFalse(stalled([(1, 1), (0, 1)]))
        self.assertTrue(stalled(progress(first + error + first.replace("kv_5","kv_7") + error)))
        self.assertFalse(stalled([]))
        self.assertTrue(stalled([(0, 0)]))
        self.assertFalse(stalled([(0, 1), (2, 0)]))
        with self.assertRaises(AssertionError):
            progress(error + mem)
        with self.assertRaises(ValueError):
            progress(turn.replace("multi_turn_base", "unknown") + error)

    def test_interleaved(self):
        text = ("DONE 1 4 multi_turn_base_1ID: miss_3, Turn: 2, Step: 0\n"
                "DONE 2 ID: memory_kv_12, Turn: 1, Step: 0\n4 memory_kv_7\n"
                "DONE ID: other, Turn: 0, Step: 03\n 4 multi_turn_miss_param_3\n"
                "DONE 4 4 \nmemory_kv_9-1\n")
        self.assertEqual([k for i,j,k in done(text)],["multi_turn_base_1","memory_kv_7","multi_turn_miss_param_3","memory_kv_9-1"])
        with self.assertRaises(AssertionError):
            done(text.replace("kv_9-1","kv_7"))
        with self.assertRaises(ValueError):
            done(text.replace("multi_turn_miss_param_3",""))
