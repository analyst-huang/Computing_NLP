"""Local exception-observer tests on short invented values, no model calls."""

from concurrent.futures import Future
from unittest import TestCase
from .window import finish_batch, overflow, report, is_independent


def source(filename, code):
    ns = {}
    exec(compile(code, filename, "exec"), ns)
    return ns


decode = source(
    "full_dialog.py",
    """
def decode(batch):
    if len(batch)>1:
        decode(batch[:1])
        decode(batch[1:])
        return
    width = batch[0][0]
    if width>40959:
        raise ValueError(f'Context overflow {width}')
    batch[0][1].set_result(width)
""",
)["decode"]
loop = source(
    "base_handler.py",
    """
def inference_multi_turn_prompting(test_entry_id,work):
    count=0
    turn_idx=2
    return work()
""",
)["inference_multi_turn_prompting"]
fmt = source(
    "qwen_fc.py",
    """
def _format_prompt():
    raise KeyError('arguments')
""",
)["_format_prompt"]


class Scheduling(TestCase):
    def test_recursive(self):
        batch = [(a, Future()) for a in (2, 40960, 6, 40972, 101, 40959)]
        finish_batch(decode, batch)
        assert all(f.done() for _, f in batch)
        for j, (n, f) in enumerate(batch):
            if n <= 40959:
                self.assertEqual(f.result(), n)
            else:
                self.assertEqual(overflow(f.exception()), (f, n))
                key = f"multi_turn_long_context_{90000+j}"
                try:
                    loop(key, f.result)
                except ValueError as e:
                    rec = report(e, key)
                    self.assertEqual(rec["width"], n)
                    self.assertEqual(rec["turn"], 2)
                    self.assertEqual(rec["step"], 0)
                    self.assertNotIn("result", rec)
                else:
                    self.fail("Expected original exception")

    def test_wrong_error(self):
        def fail(batch):
            raise ValueError("an unrelated problem")

        with self.assertRaisesRegex(ValueError, "unrelated"):
            finish_batch(fail, [(1, Future())])

    def test_format(self):
        key = "multi_turn_miss_param_10000"
        try:
            loop(key, fmt)
        except KeyError as e:
            rec = report(e, key)
            self.assertEqual(rec["id"], key)
            self.assertTrue(rec["missing_arguments"])
            self.assertNotIn("result", rec)
            with self.assertRaises(KeyError):
                report(e, key + "0")
        else:
            self.fail("Expected format error")

    def test_dependent(self):
        for key in (
            "memory_kv_999",
            "memory_vector_prereq_999",
            "made_up",
            "multi_turn_",
            "multi_turn_base_999z",
        ):
            self.assertFalse(is_independent(key))
