"""Read-only, causal, single-position replay for Qwen3.

Variants share the exact same prefix up to the last input token. Their
attention remains single-step. Each arm has its own current key and value.
We validate against all tokens of the vocabulary in a separate model call.
"""

from argparse import ArgumentParser
import time
from .common import model_at, points, cache_path, OUT, WORK, save, torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv
import torch.nn.functional as F


def untouched(layer, site, value):
    return value


def alt_rows(x, axis=0):
    return x.index_select(axis, torch.arange(x.size(axis), device=x.device) ^ 1)


class Replay:
    @torch.inference_mode()
    def __init__(self, model, tag, cache_device=None):
        self.model, self.tag = model, tag
        self.device = model.device
        self.layers = model.model.layers
        self.cases, ids, changes = points(tag)
        src = cache_path(tag, cache_device or self.device.type)
        data = torch.load(src, weights_only=True, map_location=self.device, mmap=True)
        assert data["ids"] == ids and data["changes"] == changes
        self.inputs = x = data["x"]
        self.changes = torch.tensor(
            [
                pos + len(x["input_ids"][0]) - len(ids[2 * i])
                for i, pos in enumerate(changes)
            ],
            device=self.device,
        ).repeat_interleave(2)
        self.kv = data["kv"]
        self.n = len(ids)
        self.y = (
            95642
            if tag.startswith("field-")
            else 151645 if tag.split("-")[0] in ("order", "wait", "scope") else 151657
        )
        self.target = torch.arange(self.n, device=self.device).remainder(2).eq(0)
        self.x = model.model.embed_tokens(x["input_ids"][:, -1:]).transpose(0, 1)
        self.rope = model.model.rotary_emb(self.x, x["position_ids"][:, -1:])
        self.mask = x["attention_mask"][:, None, None, :-1].bool()
        self.reference = data["z"]
        # The fixed competitor comes from the unedited non-action member of
        # the pair and is held constant across both cases and all interventions.
        other = self.reference[1::2].clone()
        other[:, self.y] = -torch.inf
        self.foil = other.argmax(-1).repeat_interleave(2)
        self.index = torch.arange(self.n, device=self.device)
        self.original = self.stats(self.reference[None])[0]

    def stats(self, logits):
        """[variant, prompt, metric] in raw logits. Positive favors stop or call."""
        assert logits.ndim == 3
        top, idx = logits.max(-1)
        wanted = logits[:, :, self.y].float()
        fixed = logits[:, self.index, self.foil].float()
        alt = torch.maximum(
            logits[:, :, : self.y].amax(-1), logits[:, :, self.y + 1 :].amax(-1)
        )
        return torch.stack(
            (
                wanted - fixed,
                wanted - alt.float(),
                (idx == self.y).float(),
                idx.float(),
                wanted,
                top.float(),
            ),
            dim=-1,
        )

    def readout(self, hidden, slim=False):
        h = self.model.model.norm(hidden)
        if slim:
            choices = torch.cat([self.foil, self.foil[:1].new_tensor([self.y])])
            v = F.linear(h, self.model.lm_head.weight[choices])
            return v[:, :, -1].float() - v[:, self.index, self.index].float()
        return self.model.lm_head(h)

    def attend(self, i, x, fn):
        layer = self.layers[i]
        att = layer.self_attn
        variants, batch, _ = x.shape
        h = fn(i, "ln1", layer.input_layernorm(x))
        q = att.q_norm(att.q_proj(h).view(variants, batch, 16, 128)).permute(1, 2, 0, 3)
        k = att.k_norm(att.k_proj(h).view(variants, batch, 8, 128)).permute(1, 2, 0, 3)
        v = att.v_proj(h).view(variants, batch, 8, 128).permute(1, 2, 0, 3)
        q, k = apply_rotary_pos_emb(q, k, *self.rope)
        q = fn(i, "q", q.permute(2, 0, 1, 3)).permute(1, 2, 0, 3)
        k = fn(i, "k", k.permute(2, 0, 1, 3)).permute(1, 2, 0, 3)
        v = fn(i, "v", v.permute(2, 0, 1, 3)).permute(1, 2, 0, 3)
        kp, vp = self.kv[i]
        # Use the exact sequence length of one arm. Packing every arm into
        # one causal sequence with a diagonal mask can change the BF16 kernel.
        mask = self.inputs["attention_mask"][:, None, None, :].bool()
        keybuf = repeat_kv(torch.cat((kp, k[:, :, :1]), 2), 2)
        valbuf = repeat_kv(torch.cat((vp, v[:, :, :1]), 2), 2)
        pieces = []
        for arm in range(variants):
            if arm:
                keybuf[:, :, -1] = k[:, :, arm].repeat_interleave(2, dim=1)
                valbuf[:, :, -1] = v[:, :, arm].repeat_interleave(2, dim=1)
            query = q[:, :, arm : arm + 1].contiguous()
            if hasattr(fn, "attention"):
                y = fn.attention(i, arm, query, keybuf, valbuf, mask, att.scaling)
            else:
                y = F.scaled_dot_product_attention(
                    query, keybuf, valbuf, attn_mask=mask, scale=att.scaling
                )
            pieces.append(y)
        z = torch.cat(pieces, dim=2)
        heads = fn(i, "head", z.permute(2, 0, 1, 3).contiguous())
        return fn(i, "att", att.o_proj(heads.view(variants, batch, -1)))

    def feed(self, i, mid, fn):
        layer = self.layers[i]
        h = fn(i, "ln2", layer.post_attention_layernorm(mid))
        gate = fn(i, "gate", layer.mlp.gate_proj(h))
        up = fn(i, "up", layer.mlp.up_proj(h))
        z = fn(i, "z", layer.mlp.act_fn(gate) * up)
        return fn(i, "mlp", layer.mlp.down_proj(z))

    @torch.inference_mode()
    def run(
        self, fn=untouched, start=0, x=None, count=1, stop=28, slim=False, hidden=False
    ):
        if x is None:
            assert start == 0
            x = self.x.expand(count, -1, -1)
        for i in range(start, stop):
            if hasattr(fn, "begin"):
                x = fn.begin(i, x)
            x = fn(i, "pre", x)
            mid = fn(i, "mid", x + self.attend(i, x, fn))
            x = fn(i, "post", mid + self.feed(i, mid, fn))
        return x if hidden else self.readout(x, slim)

    @torch.inference_mode()
    def capture(self, sites=None):
        data = {}

        def observe(i, site, t):
            if sites is None or site in sites:
                data.setdefault(i, {})[site] = t[0].clone()
            return t

        logits = self.run(observe)
        return data, logits[0]

    def check(self, logits):
        ref = self.reference.expand_as(logits)
        err = (ref.float() - logits.float()).abs()
        return dict(
            max=float(err.max()),
            mean=float(err.mean()),
            differ=int((err != 0).sum()),
            entries=err.numel(),
            top_changed=int((ref.argmax(-1) != logits.argmax(-1)).sum()),
            max_fixed=float(
                (self.stats(logits)[:, :, 0] - self.original[:, 0]).abs().max()
            ),
        )


@torch.inference_mode()
def run_check(model, tag, many=17):
    start = time.perf_counter()
    p = Replay(model, tag)
    states, one = p.capture()
    a = p.check(one[None])
    print(tag, "single", a, "time", round(time.perf_counter() - start, 2), flush=True)
    reps = [2, many]
    parallel = {}
    for n in reps:
        check = p.check(p.run(count=n))
        print(
            tag,
            "parallel",
            n,
            check,
            "time",
            round(time.perf_counter() - start, 2),
            flush=True,
        )
        parallel[n] = check
    x = p.original
    record = dict(
        tag=tag,
        n=p.n,
        single=a,
        parallel=parallel,
        contrast="stop" if p.y == 151645 else "call",
        reference=x.cpu().tolist(),
        foil=p.foil.tolist(),
        intervention_indices=p.changes.tolist(),
    )
    save(OUT / f"replay-{tag}.json", record)
    dst = WORK / "states" / (tag + ".pt")
    dst.parent.mkdir(exist_ok=True)
    torch.save(states, dst)
    return record


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--many", type=int, default=17)
    args = ap.parse_args()
    model = model_at()
    for tag in args.tags:
        run_check(model, tag, args.many)
