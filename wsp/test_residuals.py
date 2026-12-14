"""Synthetic provenance cases only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from .evaluate import hash_file
from .residuals import verify_report


class Verification(TestCase):
    def test_proof(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "model"
            dest = Path(tmp) / "probe"
            dest.mkdir()
            (home / "scripts").mkdir(parents=True)
            path = home / "scripts/full_dialog.py"
            path.write_text("# Empty example\n")
            a = "multi_turn_base_90000"
            b = "multi_turn_long_context_90000"
            c = "multi_turn_base_90001"
            first = dict(
                id=a,
                exception="KeyError",
                missing_arguments=True,
                traceback=[["qwen_fc.py", "_format_prompt", 2]],
            )
            second = dict(
                id=b,
                exception="ValueError",
                width=40960,
                traceback=[["full_dialog.py", "decode", 4]],
            )

            def use(rows, count=3, payload=0):
                report = dict(
                    source=home.name,
                    attempted=count,
                    replies_exported=payload,
                    script_sha256=hash_file(path),
                    failed=[],
                )
                for i, row in enumerate(rows):
                    f = dest / f"error-{i}.jsonl"
                    f.write_text(json.dumps(row) + "\n")
                    report["failed"].append(dict(path=f.name, sha256=hash_file(f)))
                (dest / "report.json").write_text(json.dumps(report))
                return verify_report(dest, {a, b, c}, home)

            info, seen = use([first, second])
            self.assertEqual(seen, {a, b})
            self.assertEqual(info["discarded"], 1)
            self.assertEqual(info["failures"], {"KeyError": 1, "ValueError": 1})
            for rows in (
                [first, first],
                [dict(second, width=40959)],
                [dict(first, result=["x"])],
                [dict(first, id="multi_turn_base_90002")],
                [dict(second, exception="RuntimeError")],
            ):
                with self.assertRaises(AssertionError):
                    use(rows)
            with self.assertRaises(AssertionError):
                use([first], count=2)
            with self.assertRaises(AssertionError):
                use([first], payload=1)

class RetryBudget(TestCase):
    def test_consecutive_failures(self):
        from .bounded import ready

        self.assertFalse(ready([]))
        self.assertFalse(ready([(22,0)]))
        self.assertFalse(ready([(9,0)]))
        self.assertTrue(ready([(0,0)]))
        self.assertTrue(ready([(9,0),(11,0)]))
        self.assertTrue(ready([(99,1),(7,12),(2,9)]))
        self.assertFalse(ready([(16,1),(13,0)]))
        self.assertFalse(ready([(4,11),(23,0)]))
        self.assertTrue(ready([(0,17),(0,19)]))

