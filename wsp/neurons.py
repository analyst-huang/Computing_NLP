"""An alternative to linear updates: repurpose a small SwiGLU unit.

Use the gate input for the end-of-call token and the multiplicative input for
the remaining dependency. Only forward statistics of hand-written stimuli
and original weights are used. No benchmark data, optimizer, or gradients.
"""

import json
from safetensors import safe_open
from .probe import BASE, EVIDENCE, WORK, torch
from .scope import mask
from .context import orthogonal
from .checkpoint import INDEX


def normalized(data, layer, gamma):
    mid = data[f"mid{layer}"].float()
    return (
        gamma * (mid * torch.rsqrt(mid.square().mean(-1, keepdim=True) + 1.0e-6)).to(gamma.dtype)
    ).float()


def original(layer, suffix):
    name = f"model.layers.{layer}.{suffix}.weight"
    idx = json.loads((BASE / INDEX).read_text())["weight_map"]
    with safe_open(BASE / idx[name], framework="pt") as f:
        return f.get_tensor(name).clone()


def project(v, controls):
    k = orthogonal(v, controls)
    return k / (v @ k)


def roles(data):
    stop = mask(data, "stop")
    more = mask(data, "more")
    positions = stop | more
    groups = {"offsite": ~positions}
    if "dependent" in data["group"]:
        for g in (
            "dependent",
            "conditional",
            "single_read",
            "two_reads",
            "two_writes",
            "independent",
        ):
            groups[g] = (more if g in ("two_reads", "two_writes", "independent") else stop) & mask(
                data, None, g
            )
    else:
        groups["more"] = more
        groups["stop"] = stop
    return groups


def metrics(d, values):
    records = {}
    for category, ix in roles(d).items():
        z = values[ix]
        records[category] = dict(
            n=len(z),
            mean=float(z.mean()),
            std=float(z.std()),
            p99_abs=float(z.abs().quantile(0.99)),
            max_abs=float(z.abs().max()),
        )
    return records


def vectors(core, d, validation, j):
    gamma = original(j, "post_attention_layernorm")
    h, y, z = [normalized(data, j, gamma) for data in (d, core, validation)]
    end = mask(d, ("stop", "more"))
    prev = mask(core, ("stop", "more"))
    # Two means define the gate calibration. The coordinate reads +6 after a
    # call on average, and -8 elsewhere. Seeing only a dependency is insufficient.
    token = torch.cat([h[end], y[prev]]).mean(0)
    background = torch.cat([h[~end], y[~prev]]).mean(0)
    g = 6.0 * project(token, [background]) - 8.0 * project(background, [token])

    # Repeatedly requested, independent operations and a completed operation
    # should not trigger the intervention even at the same token.
    def centroid(x, role, group):
        return x[mask(d, role, group)].mean(0)

    controls = [centroid(h, "more", kind) for kind in ("independent", "two_reads", "two_writes")]
    controls += [centroid(h, "stop", kind) for kind in ("has_result", "single_read")]
    controls += [y[mask(core, role)].mean(0) for role in ("more", "stop")]
    controls.append(background)
    u = project(centroid(h, "stop", ("dependent", "conditional")), controls)
    out = d[f"res{j}"].float()
    a = centroid(out, "stop", "conditional") - centroid(out, "stop", "dependent")
    b = centroid(out, "stop", "single_read") - centroid(out, "more", "independent")
    # A parameter-only rank criterion picks the native unit with the
    # smallest product of the three vector norms, independently of responses.
    rg, ru, rw = [original(j, "mlp." + name + "_proj").float() for name in ("gate", "up", "down")]
    sizes = rg.norm(dim=1) * ru.norm(dim=1) * rw.norm(dim=0)
    smallest = int(sizes.argmin())
    silu = torch.nn.functional.silu
    unit = float(silu(torch.tensor(6.0)))
    diagnostics = dict(
        unit=smallest,
        projector_norms=[float(v.norm()) for v in (g, u, a / unit, b / unit)],
        replaced_norms=[float(v.norm()) for v in (rg[smallest], ru[smallest], rw[:, smallest])],
    )
    for label, data, h0 in [("design", core, y), ("paired", d, h), ("dev", validation, z)]:
        gate = h0 @ g.bfloat16().float()
        read = h0 @ u.bfloat16().float()
        activation = silu(gate) * read / unit
        diagnostics[label] = dict(
            gate=metrics(data, gate), read=metrics(data, read), activation=metrics(data, activation)
        )
    return smallest, {"gate": g, "up": u, "branch": a / unit, "finish": b / unit}, diagnostics


def suite():
    def load(n):
        return torch.load(WORK / f"{n}.pt", weights_only=True, map_location="cpu")

    core, design, dev = [load("scope-" + s) for s in ("design", "wait_design", "wait_dev")]
    bank = load("wait")
    proposals, report = {}, {}
    for j in (16, 20, 23, 24):
        unit, vectors0, report[j] = vectors(core, design, dev, j)
        for kind, v in vectors0.items():
            bank[f"unit_{kind}.{j}"] = (v, torch.ones(1))

        def edits(direction, alpha):
            return [
                dict(
                    op="replace",
                    matrix=mat,
                    layer=j,
                    column=unit,
                    name=f"unit_{key}.{j}",
                    scale=(alpha if mat == "down" else 1.0),
                )
                for mat, key in (("gate", "gate"), ("up", "up"), ("down", direction))
            ]

        for write in ("branch", "finish"):
            proposals[f"{write}_{j}"] = edits(write, 0.75)
        proposals[f"mute_{j}"] = [edits("branch", 0.0)[-1]]
        stats = report[j]["dev"]["activation"]
        print(
            j,
            unit,
            "offsite",
            round(stats["offsite"]["max_abs"], 4),
            " ".join(
                k + "=%.2f±%.2f" % (r["mean"], r["std"]) for k, r in stats.items() if k != "offsite"
            ),
        )
    return bank, proposals, report


if __name__ == "__main__":
    torch.set_num_threads(2)
    bank, plans, report = suite()
    torch.save(bank, WORK / "neurons.pt")
    (EVIDENCE / "plan-neurons.json").write_text(json.dumps(plans, indent=2) + "\n")
    (EVIDENCE / "neuron-features.json").write_text(json.dumps(report, indent=2) + "\n")
