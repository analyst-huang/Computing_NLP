"""Isolate the extra reader on the two final gates at natural clause ends.

Hold the entire input, all other gates, ups and writes fixed. Verify the
identity of substituting the two actual BF16 gate outputs with physical
reversion. Difference transfer uses FP32 differences of those BF16
outputs. The test with a changed authorization word intervenes only
on this increment, not on other consequences of the changed user word.
"""

from .common import OUT, torch, model_at, save
from .scope_handoff import audit, physical, load, TAG, CELLS
from .suffix_screen import Stored
from .free import fingerprint
from .weights import variant
from .echo_turn import END
from .offtarget import measure

CANDIDATES = ("joinlimit", "joingentle", "joinany", "joingroup")


@torch.inference_mode()
def compare(m, code):
    d = load(code)
    y = d["x27"]
    net = m.model.layers[27].mlp
    scores = {}

    def finish(k, signal):
        z = m.model.norm(d["mid"] + signal)
        scores[k] = torch.cat([measure(m.lm_head(b), END) for b in z.split(64)])
        return z

    with Stored(m, TAG).active():
        assert d["model"] == fingerprint(m)
        finish("original", net(y))
        with variant(m, physical("denysafe")):
            old = finish("denysafe", net(y))
            before = net.gate_proj(y)
            writes = net.down_proj.weight[:, CELLS].clone()
            up_before = net.up_proj(y)
        for key in CANDIDATES:
            with variant(m, physical(key)):
                new = finish(key, net(y))
                if key == "joinlimit":
                    target = new
                assert torch.equal(writes, net.down_proj.weight[:, CELLS])
                assert torch.equal(up_before, net.up_proj(y))
        with variant(m, physical("joinlimit")):
            g = net.gate_proj(y)
            delta = g[:, CELLS].float() - before[:, CELLS].float()

            def set_gates(k, values):
                t = g.clone()
                t[:, CELLS] = values.to(g)
                return finish(k, net.down_proj(net.act_fn(t) * up_before))

            assert torch.equal(
                target, set_gates("identity", before[:, CELLS].float() + delta)
            )
            assert torch.equal(old, set_gates("revert", before[:, CELLS]))
            assert torch.equal(scores["joinlimit"], scores["identity"])
            assert torch.equal(scores["denysafe"], scores["revert"])
            set_gates("reflect", before[:, CELLS].float() - delta)
            set_gates("twice", g[:, CELLS].float() + delta)
            for j in range(2):
                q = before[:, CELLS].float()
                q[:, j] += delta[:, j]
                set_gates("only_" + str(j), q)
            indexes = torch.arange(len(delta))
            records = d["records"]
            if code == "multiple":
                x = torch.tensor([r["kind"] == "two" for r in records])
                choices = {
                    str(i): torch.where(x, indexes ^ i, indexes) for i in (1, 2, 3)
                }
            else:
                v = indexes.clone()
                for i, r in enumerate(records):
                    if r["donor"]:
                        v[i], v[i - 1] = i - 1, i
                choices = {"permission": v}
            for label, peer in choices.items():
                assert torch.equal(peer[peer], indexes)
                set_gates("transfer_" + label, before[:, CELLS].float() + delta[peer])
    result = audit(scores, d, code)
    result.update(
        input=d["stimuli"],
        src_model=d["model"],
        increment=delta.tolist(),
        values={k: v.tolist() for k, v in scores.items()},
    )
    save(OUT / f"joined-handoff-{code}.json", result)
    print(code, result["match"], result["n"], flush=True)


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    m = model_at()
    for code in ("single", "multiple"):
        compare(m, code)
