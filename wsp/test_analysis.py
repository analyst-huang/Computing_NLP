"""Checks for the paired analysis. Uses only fabricated response records."""

import unittest
from .paired import exact_p, summarize
from .benchmark import parsed, route, group_key, components
from .formats import bare_call, usable
from .probe import OPEN, CLOSE, WORK, torch


def fake(text):
    return {"result": text, "output_token_count": 1}


class Analysis(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(exact_p(0, 0), 1)
        self.assertEqual(exact_p(7, 7), 1)
        self.assertEqual(exact_p(0, 8), 2 / 256)
        self.assertEqual(exact_p(3, 6), exact_p(6, 3))

    def test_intervals(self):
        rows = [dict(category="s", cluster=i // 2, base=0, edit=1) for i in range(20)]
        a = summarize(rows)
        self.assertEqual(a["clusters"], 10)
        self.assertEqual(a["paired_95_pp"], [100, 100])
        self.assertEqual(a["cluster_95_pp"], [100, 100])
        for i in range(10):
            rows[i].update(base=1, edit=0)
        a = summarize(rows)
        self.assertEqual(a["net"], 0)
        self.assertEqual(a["gains"], 10)
        self.assertEqual(a["losses"], 10)
        self.assertLess(a["cluster_95_pp"][0], a["paired_95_pp"][0])

    def test_formats(self):
        x = OPEN + '\n{"name":"foo","arguments":{"k":2}}\n' + CLOSE
        self.assertEqual(parsed("hello")[0], "text")
        self.assertEqual(parsed("")[0], "empty")
        self.assertEqual(parsed(OPEN)[0], "marker_without_call")
        self.assertEqual(parsed(x + OPEN)[0], "partial")
        self.assertEqual(parsed(x)[0], "call")
        self.assertEqual(route(fake(x), fake(x + x))["transition"], "more_calls")
        self.assertEqual(
            route(fake(x), fake(x.replace("foo", "bar")))["transition"], "different_names"
        )
        self.assertEqual(route(fake(x), fake("Unable."))["transition"], "call_to_text")
        self.assertEqual(group_key("live_test", "live_test_256-44-19"), "live_test_doc_44")

    def test_untagged(self):
        call = '{"name": "foo", "arguments": {}}'
        for text in [call, "[ " + call + " ]", "```json\n" + call + "\n```"]:
            self.assertTrue(bare_call(text))
            self.assertEqual(parsed(text)[0], "untagged_json")
            self.assertFalse(
                usable(dict(response=text, status="ok", truncated=False, malformed=False))
            )
        for text in ("", "[]", '{"name":"foo"}', "A possible example is " + call):
            self.assertFalse(bare_call(text))

    def test_argument_audit(self):
        from .benchmark import arguments_changed

        a = [{"f": {"a": 1}}, {"f": {"b": 2}}]
        b = [{"f": {"a": 1, "b": 2}}, {"f": {"a": 1, "c": 5}}]
        self.assertEqual(arguments_changed(a, b), "added_arguments_only")
        self.assertEqual(arguments_changed(b, a), "removed_arguments_only")
        self.assertEqual(arguments_changed(a, a[::-1]), "reordered_calls")
        self.assertEqual(arguments_changed(a, a), "same_calls")
        self.assertEqual(
            arguments_changed([{"f": {"x": 1}}], [{"f": {"x": True}}]), "changed_values_only"
        )

    def test_metrics(self):
        from .benchmark import categories

        table = {c: dict(base=1, edit=1, n=2) for cats in categories().values() for c in cats}
        table["simple_java"]["edit"] = 2
        table["live_irrelevance"]["edit"] = 0
        table["live_simple"] = dict(base=5, edit=10, n=10)
        parts = components(table)
        self.assertAlmostEqual(parts["non_live_ast"]["delta_pp"], 50 / 12)
        self.assertAlmostEqual(parts["irrelevance_mean"]["delta_pp"], -25)
        self.assertAlmostEqual(parts["live_ast"]["delta_pp"], 500 / 16)
        self.assertAlmostEqual(sum(v["weight"] for v in parts.values()), 0.8)

    def test_manifest(self):
        import copy
        from .checkpoint import same_manifest

        reference = dict(
            changes={
                "w": {"frobenius": 5.0, "relative_frobenius": 0.1, "after_sha256": "weight-hash"}
            },
            checkpoint_sha256={"model": "archive-hash"},
        )
        x = copy.deepcopy(reference)
        x["changes"]["w"]["frobenius"] += 1.0e-6
        self.assertTrue(same_manifest(reference, x))
        x["changes"]["w"]["after_sha256"] = "wrong"
        self.assertFalse(same_manifest(reference, x))
        x = copy.deepcopy(reference)
        x["checkpoint_sha256"]["model"] = "wrong"
        self.assertFalse(same_manifest(reference, x))

    def test_factor_integrity(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from .checkpoint import patch_files, read_patch

        specs = [dict(op="mlp", layer=2, name="trial", scale=0.25)]
        a, b = torch.randn(32), torch.randn(819)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "test"
            patch_files(out, specs, {"trial": (a, b)})
            ops, factors = read_patch(out)
            self.assertEqual(ops, specs)
            self.assertTrue(torch.equal(factors["trial"][0], a))
            p = out / "factors.safetensors"
            data = bytearray(p.read_bytes())
            data[-1] ^= 1
            p.write_bytes(data)
            with self.assertRaises(ValueError):
                read_patch(out)

    def test_integer_rounding(self):
        import numpy as np
        from .bits import as_bf16, as_f32

        t = np.arange(65536, dtype=np.uint16)
        finite = (t & 0x7F80) != 0x7F80
        self.assertTrue(np.array_equal(t[finite], as_bf16(as_f32(t[finite]))))
        tied = np.array([1 + 2**-8, 1 + 3 * 2**-8, -1 - 2**-8, -1 - 3 * 2**-8], dtype=np.float32)
        self.assertEqual(as_f32(as_bf16(tied)).tolist(), [1.0, 1.0 + 2**-6, -1.0, -1.0 - 2**-6])

    def test_replacement_after_write(self):
        import numpy as np
        from .bits import as_bf16, manual

        a = torch.arange(16, dtype=torch.float32) / 8
        b = torch.tensor([1.0, 0.0, 2.0, 0.0])
        factors = {"first": (a, b), "after": (-a, torch.ones(1))}
        operations = [
            dict(op="mlp", name="first", scale=0.25),
            dict(op="replace", name="after", matrix="down", column=2, scale=0.5),
        ]
        base = np.zeros((16, 4), dtype=np.uint16)
        edited = manual(base, operations, factors)
        self.assertTrue(np.array_equal(edited[:, 0], as_bf16((a / 4).numpy())))
        self.assertTrue(np.array_equal(edited[:, 2], as_bf16((-a / 2).numpy())))
        self.assertEqual(edited[:, 1::2].sum(), 0)

    def test_attribution(self):
        from .effects import effects

        data = [
            dict(base=0, opening=1, arguments=0, no_sequence=1, edited=1, random=0),
            dict(base=1, opening=1, arguments=1, no_sequence=1, edited=0, random=1),
            dict(base=0, opening=0, arguments=0, no_sequence=1, edited=1, random=1),
            dict(base=0, opening=0, arguments=0, no_sequence=0, edited=1, random=0),
        ]
        r = effects([dict(x, category="cat", cluster=i) for i, x in enumerate(data)])
        self.assertEqual(r["interaction"]["net"], 1)
        self.assertEqual(
            r["where_observed"],
            {
                "gains_opening_alone_also": 1,
                "losses_requires_sequence_in_combination": 1,
                "gains_joint_only": 1,
                "gains_requires_sequence_in_combination": 1,
            },
        )
        self.assertEqual(r["sequence_given_both"]["net"], 0)
        self.assertEqual(r["sequence_given_both"]["losses"], 1)

    def test_neuron_surgery(self):
        from .edits import change, key

        a = torch.zeros((6144, 2048), dtype=torch.bfloat16)
        spec = dict(op="replace", layer=4, matrix="gate", column=234, scale=0.5, name="trial")
        factors = {"trial": (torch.ones(2048), torch.ones(1))}
        b = change(a, spec, factors)
        self.assertEqual(key(spec), "model.layers.4.mlp.gate_proj.weight")
        self.assertEqual(int(a.count_nonzero()), 0)
        self.assertEqual(int(b.count_nonzero()), 2048)
        self.assertTrue((b[234] == 0.5).all())
        self.assertTrue(torch.equal(change(a.T, dict(spec, matrix="down"), factors), b.T))

    def test_recipe(self):
        # Orthogonality is a property of the FP32 factors, not an assumption
        # about the effect of the rounded archive.
        if not (WORK / "scope-design.pt").exists():
            self.skipTest("Activation cache absent")
        from .context import rank_factors, centroids

        d = torch.load(WORK / "scope-design.pt", weights_only=True)
        groups = centroids(d)
        for n in [32, 128, None]:
            a, b = rank_factors(d, 16, "mismatch", n)
            if n is not None:
                self.assertEqual(int(torch.count_nonzero(b)), n)
            z = d["z16"].float()
            self.assertAlmostEqual(float(z[groups["mismatch"]].mean(0) @ b), 1, places=5)
            for g in ("yes", "chat", "finished", "next", "close", "comma"):
                self.assertAlmostEqual(float(z[groups[g]].mean(0) @ b), 0, places=5)


if __name__ == "__main__":
    unittest.main()
