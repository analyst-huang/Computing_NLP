"""Verify natural decision landmarks and short sequence replay."""

from unittest import TestCase
from .selectivity import points, BEGIN, END, resources, measure, Program
from .common import torch, model_at, WORK
from .weights import read
from .free import cases, fingerprint


def response(tk, text):
    return tk.encode(text, add_special_tokens=False) + [END]


class Positions(TestCase):
    def test_plain(self):
        tk, _ = resources()
        self.assertEqual(list(points(tk, [END])), [("first", 0)])
        self.assertEqual(list(points(tk, [1, END])), [("first", 0), ("after_text", 1)])
        self.assertEqual(
            list(points(tk, [1, 2, 3, 4, 5, 6, END])),
            [("first", 0), ("after_text", 6), ("prose", 3)],
        )
        self.assertEqual(list(points(tk, [1, 2, 3, 4, 5, 6])), [("first", 0)])

    def test_landmarks(self):
        tk, _ = resources()
        c = cases("fields")[0]
        y = response(tk, c.answer())
        self.assertEqual(y[0], BEGIN)
        z = dict(points(tk, y))
        self.assertEqual(
            set(z), {"first", "name", "after_tag", "after_value", "argument_start"}
        )
        self.assertTrue(tk.decode(y[1 : z["argument_start"]]).endswith('"arguments":'))
        empty = cases("blank")[0].answer()
        ids = response(tk, empty)
        hit = dict(points(tk, ids))
        self.assertIn("argument_start", hit)
        self.assertNotIn("after_value", hit)
        self.assertEqual(ids[hit["argument_start"]], 4687)
        two = response(tk, "Done. I have to check the next item on this list.")
        q = dict(points(tk, two))
        self.assertIn("after_period", q)
        self.assertEqual(len(set(q.values())), len(q))
        self.assertEqual(y[z["after_tag"]], END)
        self.assertTrue(tk.decode(y[1 : z["name"]]).endswith('"name": "'))
        self.assertTrue(tk.decode([y[z["after_value"]]]).startswith('"'))
        other = response(tk, "First I will look it up.\n\n" + c.answer())
        onset = dict(points(tk, other))
        self.assertEqual(other[onset["after_text"]], BEGIN)
        self.assertLess(onset["prose"], onset["after_text"])
        self.assertEqual(len(set(onset.values())), len(onset))
        # Unfinished output with no tool name.
        self.assertEqual(list(points(tk, [BEGIN, BEGIN, BEGIN])), [("first", 0)])
        tag = tk.encode("</tool_call>", add_special_tokens=False)[0]
        malformed = [tag, BEGIN, tag, END]
        self.assertEqual(
            list(points(tk, malformed)),
            [("first", 0), ("after_text", 1), ("after_tag", 3)],
        )

    def test_group(self):
        from .selectivity import summarize
        import numpy as np

        meta = [
            dict(role="first", token=1),
            dict(role="first", token=2),
            dict(role="first", token=3),
        ]
        t = {"all": np.array([[1, 2, 0.4, 0.2], [2, 2, 0, 0], [7, 3, 0.2, 0.1]])}
        before = summarize(meta, t, "base")["first"]
        after = summarize(meta, t, "mi")["first"]
        self.assertEqual(before["replayed"], 2)
        self.assertEqual(after["replayed"], 2)
        self.assertEqual(before["conditions"]["all"]["flips"], 2)
        self.assertEqual(after["conditions"]["all"]["flips_on_replay"], 1)


if __name__ == "__main__":
    tk, h = resources()
    m = model_at()
    before = fingerprint(m)
    data = []
    for case in [cases("fields")[0], cases("cube")[1]]:
        q = tk.encode(case.prompt(h), add_special_tokens=False)
        r = response(
            tk,
            case.answer() if case.calls else "The requested value has been retrieved.",
        )
        rows = [
            dict(uid=case.uid, role=k, step=j, token=r[j]) for k, j in points(tk, r)
        ]
        data.append((q + r[:-1], len(q), rows))
    with torch.inference_mode():
        prog = Program(
            m,
            {
                k: read(WORK / "plans" / ("stage-" + k))
                for k in ("vfull", "steady", "timing")
            },
        )
        rep = measure(prog, data, "base", ["alone", "without"])
        print(len(rep["scores"]), [(k, v["n"]) for k, v in rep["summary"].items()])
        assert fingerprint(m) == before
