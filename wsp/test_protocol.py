"""Lightweight tests of the independent problems, score summaries and surgery."""

import unittest
from . import anchors, edits
from .probe import BASE, CALL_ID, CLOSE, OPEN, torch, formatter
from .generate import dataset, diagnosis
from .external import split
from transformers import AutoTokenizer


class Stimuli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
        cls.handler = formatter()

    def test_tools(self):
        seen = set()
        for name in (
            "design",
            "dev",
            "flow",
            "mix",
            "arg",
            "hold",
            "flow_hold",
            "mix_hold",
            "arg_hold",
            "slot_design",
            "slot_dev",
            "slot_hold",
            "empty_design",
            "empty_dev",
            "empty_hold",
            "dep_design",
            "dep_dev",
            "dep_hold",
            "dep_alias",
            "bundle_dev",
            "bundle_hold",
            "wait_design",
            "wait_dev",
            "wait_hold",
            "if_design",
            "if_dev",
            "if_hold",
            "polarity_dev",
            "polarity_hold",
            "prod_design",
            "prod_dev",
            "prod_hold",
        ):
            prompts = dataset(name)
            for case in prompts:
                self.assertNotIn(case.uid, seen)
                seen.add(case.uid)
                names = {t["name"]: t for t in case.tools}
                self.assertEqual(len(names), len(case.tools))
                for call in case.calls:
                    schema = names[call["name"]]["parameters"]
                    args = call["arguments"]
                    self.assertTrue(
                        set(schema["required"]) <= args.keys() <= schema["properties"].keys()
                    )
                anchors.render(case, self.tok, self.handler)

    def test_split(self):
        a, b = split()
        self.assertFalse(set(c.uid for c in a).intersection(c.uid for c in b))
        keys = lambda cs: {t["name"].casefold() for c in cs for t in c.tools}
        self.assertFalse(keys(a).intersection(keys(b)))
        self.assertEqual((len(a), len(b)), (576, 480))

    def test_events(self):
        for case in anchors.select("hard"):
            f = anchors.render(case, self.tok, self.handler)
            start, role = f.events[0]
            self.assertEqual(role, "start" if case.calls else "abstain")
            self.assertEqual(
                start, len(self.tok.encode(case.prompt(self.handler), add_special_tokens=False))
            )
            if case.calls:
                self.assertEqual(f.ids[start], CALL_ID)
                self.assertEqual(f.ids[f.events[-1][0]], self.tok.eos_token_id)

    def test_separator(self):
        for case in dataset("empty_design") + dataset("bundle_dev"):
            a, b = [anchors.render(case, self.tok, self.handler, extra) for extra in (False, True)]
            self.assertEqual(a.ids, b.ids)
            self.assertEqual(a.events, [p for p in b.events if p[1] != "endname"])
            before_args = [p for p, role in b.events if role == "endname"]
            self.assertEqual(len(before_args), len(case.calls))
            for k in before_args:
                self.assertTrue(self.tok.decode(b.ids[k : k + 6]).startswith('", "arguments":'))

    def test_crossed_conditions(self):
        from collections import Counter

        for name in ("if_design", "if_dev", "if_hold"):
            cases = dataset(name)
            self.assertEqual(
                Counter(c.group for c in cases),
                {
                    "different0": 24,
                    "equal0": 24,
                    "different1": 24,
                    "equal1": 24,
                },
            )
            self.assertTrue(all(bool(c.calls) == c.group.startswith("equal") for c in cases))
            self.assertEqual(len(set(c.prompt(self.handler) for c in cases)), 96)

    def test_negation(self):
        from collections import Counter

        for which in ("design", "dev", "hold"):
            cases = dataset("prod_" + which)
            count = 72 if which == "design" else 48
            self.assertEqual(
                Counter(c.group for c in cases),
                {k: count for k in ("pos_diff", "pos_same", "neg_diff", "neg_same")},
            )
            for c in cases:
                self.assertEqual(bool(c.calls), c.group in ("neg_diff", "pos_same"))
            self.assertEqual(len(set(c.prompt(self.handler) for c in cases)), 4 * count)
        for which in ("dev", "hold"):
            cases = dataset("polarity_" + which)
            self.assertEqual(len(set(c.prompt(self.handler) for c in cases)), 128)
            for c in cases:
                if c.group.startswith(("when_", "unless_")):
                    self.assertEqual(bool(c.calls), c.group.endswith("_act"))

    def test_execution_defaults(self):
        from .execution import same_action
        from .rounds import sessions
        import copy

        for part in ("dev", "hold"):
            data = list(sessions(part))
            self.assertEqual(len(data), 72)
            for task in data:
                if task.mode == "then":
                    call = task.actions[1][0]
                    other = copy.deepcopy(call)
                    other["arguments"]["priority"] = 1
                    self.assertTrue(same_action([call], [other], task.tools))
                    other["arguments"]["priority"] = 4
                    self.assertFalse(same_action([call], [other], task.tools))
                    self.assertFalse(same_action([call], [call, call], task.tools))
                if task.mode == "priority":
                    call = task.actions[1][0]
                    other = copy.deepcopy(call)
                    del other["arguments"]["priority"]
                    self.assertFalse(same_action([call], [other], task.tools))

    def test_ordinary(self):
        from .validation import ordinary

        pairs = list(ordinary())
        self.assertEqual(len(pairs), 72)
        self.assertEqual(len({c.uid for c, target in pairs}), 72)
        self.assertTrue(all(not c.calls and not c.tools and target for c, target in pairs))

    def test_diagnosis(self):
        for case in dataset("dev"):

            def code(x):
                return diagnosis(case, x, self.handler, 10, False, x.startswith(OPEN))["status"]

            self.assertEqual(code(case.answer() if case.calls else "No."), "ok")
            self.assertEqual(code(OPEN + "\nnot JSON\n" + CLOSE), "format")
            self.assertEqual(code(OPEN), "format")
            if case.calls:
                self.assertEqual(code("No."), "no_call")
            else:
                self.assertEqual(code(""), "empty")


class Weights(unittest.TestCase):
    def test_slices(self):
        x = torch.ones((2048, 2048), dtype=torch.bfloat16)
        y = edits.change(x, edits.head(12, [3, 6], 0.5))
        self.assertTrue(x.eq(1).all())
        self.assertEqual(int((y != x).sum()), 2 * 128 * 2048)
        self.assertTrue(y[:, 3 * 128 : 4 * 128].eq(0.5).all())
        self.assertTrue(y[:, 6 * 128 : 7 * 128].eq(0.5).all())

    def test_outer(self):
        x = torch.zeros(3, 4, dtype=torch.bfloat16)
        spec = dict(op="mlp", name="x", scale=0.25)
        a, b = torch.arange(3.0), torch.arange(4.0)
        self.assertTrue(
            torch.equal(edits.change(x, spec, {"x": (a, b)}).float(), a[:, None] * b[None, :] / 4)
        )


if __name__ == "__main__":
    unittest.main()
