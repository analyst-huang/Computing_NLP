"""Small, reversible test interventions on parameters, never on sampling."""

from contextlib import contextmanager
import torch


def head(layer, heads, scale):
    return dict(
        op="head", layer=layer, heads=[heads] if isinstance(heads, int) else heads, scale=scale
    )


def key(spec):
    if spec["op"] == "replace":
        matrix = spec["matrix"]
        if matrix not in ("gate", "up", "down"):
            raise ValueError(matrix)
        return f"model.layers.{spec['layer']}.mlp.{matrix}_proj.weight"
    what = {
        "head": "self_attn.o_proj",
        "mlp": "mlp.down_proj",
        "attention": "self_attn.o_proj",
        "neuron": "mlp.down_proj",
        "sharp": "self_attn.q_norm",
    }[spec["op"]]
    return f"model.layers.{spec['layer']}.{what}.weight"


@torch.inference_mode()
def change(original, spec, factors=None):
    x = original.float().clone()
    if spec["op"] == "replace":
        index = spec["column"]
        assert 0 <= index < 6144
        v = factors[spec["name"]][0].to(x) * spec["scale"]
        assert v.shape == (2048,)
        if spec["matrix"] == "down":
            assert x.shape == (2048, 6144)
            x[:, index] = v
        else:
            assert x.shape == (6144, 2048)
            x[index, :] = v
    elif spec["op"] == "head":
        assert x.shape == (2048, 2048)
        for h in spec["heads"]:
            assert 0 <= h < 16
            x[:, 128 * h : 128 * (h + 1)] *= spec["scale"]
    elif spec["op"] == "sharp":
        x.mul_(spec["scale"])
    elif spec["op"] == "neuron":
        x[:, spec["columns"]] *= spec["scale"]
    else:
        a, b = factors[spec["name"]]
        x.add_(torch.outer(a.to(x), b.to(x)), alpha=spec["scale"])
    assert x.isfinite().all()
    return x.to(original.dtype)


@torch.inference_mode()
def inject(model, specs, factors=None):
    for spec in specs:
        p = model.get_parameter(key(spec))
        p.copy_(change(p, spec, factors))


@contextmanager
def variant(model, specs, factors=None):
    with torch.inference_mode():
        original = {key(s): model.get_parameter(key(s)).clone() for s in specs}
        try:
            inject(model, specs, factors)
            yield model
        finally:
            for k, v in original.items():
                model.get_parameter(k).copy_(v)
