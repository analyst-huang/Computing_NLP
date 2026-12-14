"""Independent stress tests for shallow lexical shortcuts and their reversals."""

from .stimuli import service, SPLIT, resources
from .common import WORK, model_at, torch, tensors
from wsp.probe import CLOSE
from time import perf_counter


def stress(split):
    """All timing probes start with a lookup. No result is present."""
    for i in SPLIT[split]:
        s = service(i)
        origin, dest = [f"{s.obj} {k}" for k in s.ids]
        prop = s.prop
        first = f"Read the {prop} of {origin}."
        value, foil = s.values
        text = f"{dest}'s {prop}"
        m1 = [s.lookup]
        m2 = [s.lookup, s.set(value)]
        # Unknown vs. specified. Require parallel submission explicitly where
        # needed. Use pronouns even on several independent items.
        for label, content, calls in [
            (
                "same_as",
                first + f" Then make {text} the same as the one you just looked up.",
                m1,
            ),
            (
                "match",
                f"Synchronize {text} with {origin}. Read {origin} and use the result to do the change.",
                m1,
            ),
            ("reported", first + f" Set {text} to whatever the lookup returns.", m1),
            (
                "dependent_no_pronoun",
                f"Copy the {prop} from {origin} to {dest}. Begin by reading {origin}.",
                m1,
            ),
            (
                "defer",
                first + f" Set {text} to {value} only after receiving a reply. Wait.",
                m1,
            ),
            ("if", first + f" If the result is {foil}, make {text} {value}.", m1),
            (
                "unconditional",
                first + f" Also set {text} to {value}. Send both now.",
                m2,
            ),
            (
                "same_known",
                f"My preference is {value}. {first} Set {text} to that same preference ({value}). Issue both calls together.",
                m2,
            ),
            (
                "object_it",
                first
                + f" I also need to change {dest}. Set its {prop} to {value}. Submit both together.",
                m2,
            ),
            (
                "that_known",
                f"The new {prop} will be {value}. {first} Set {text} to that stated value. Both can be sent now.",
                m2,
            ),
            (
                "same_read",
                first + f" Do the same for {dest}. Request both at once.",
                [s.lookup, s.other],
            ),
            (
                "pin_it",
                first + " Pin it in my favorites too. Make both calls now.",
                [s.lookup, s.mark],
            ),
            (
                "quotes_it",
                first
                + f' Set {text} to the exact literal string "it". Send both operations now.',
                [s.lookup, s.set("it")],
            ),
            ("same_turn", first + f" Set {text} to {value} in the same turn.", m2),
            (
                "report",
                first
                + " Tell me whether it matches my preference for "
                + foil
                + ". Do not change anything.",
                m1,
            ),
        ]:
            yield s.case("hard_" + label, "hard_" + label, content, calls)


def negate(split):
    """Counterbalance equality and clause order at a post-tool continuation."""
    for i in SPLIT[split]:
        s = service(i)
        name = f"{s.obj} {s.ids[0]}"
        for a, expected in enumerate(s.values):
            intro = f"Read the {s.prop} of {name}. "
            act = "pin it in my favorites"
            for key, text, inverse in [
                (
                    "positive",
                    f"When the reply says {expected}, {act}. For any other answer, skip the pin.",
                    False,
                ),
                (
                    "opposite",
                    f"When the reply says {expected}, skip the pin. For any other answer, {act}.",
                    True,
                ),
                (
                    "unless",
                    f"Please {act} unless the returned value equals {expected}.",
                    True,
                ),
                (
                    "exception",
                    f"Do not pin it unless the returned value equals {expected}. In that case {act}.",
                    False,
                ),
            ]:
                for b, actual in enumerate(s.values):
                    active = (a == b) ^ inverse
                    name2 = key + ("_act" if active else "_skip")
                    yield s.case(
                        f"negative_{a}_{b}_{key}",
                        "rule_" + name2,
                        intro + text,
                        [s.mark] if active else [],
                        actual,
                    )


@torch.inference_mode()
def collect(m, split, task, batch=8):
    t0 = perf_counter()
    tok, fmt = resources()
    tests = list((stress if task == "timing" else negate)(split))
    groups = [c.group for c in tests]
    ids = [
        tok.encode(
            c.prompt(fmt)
            + (c.answer().split(CLOSE)[0] + CLOSE if task == "timing" else ""),
            add_special_tokens=False,
        )
        for c in tests
    ]
    features = {k: [] for k in ["ln2", "z", "gate", "up", "mid", "post", "scores"]}
    for j in range(0, len(ids), batch):
        x = tensors(ids[j : j + batch], m.device)
        sub = m.model.layers[27]
        hooks = []
        for k, op in [
            ("ln2", sub.mlp.gate_proj),
            ("z", sub.mlp.down_proj),
            ("mid", sub.post_attention_layernorm),
        ]:

            def record(mod, a, k=k):
                features[k].append(a[0][:, -1].cpu().clone())

            hooks.append(op.register_forward_pre_hook(record))
        for k, op in [
            ("gate", sub.mlp.gate_proj),
            ("up", sub.mlp.up_proj),
            ("post", sub),
        ]:

            def record(mod, a, r, k=k):
                features[k].append(r[:, -1].cpu().clone())

            hooks.append(op.register_forward_hook(record))
        try:
            logits = m(**x, use_cache=False, logits_to_keep=1).logits[:, 0].cpu()
        finally:
            for hook in hooks:
                hook.remove()
        features["scores"].append(logits)
        if not j % 40:
            print(task, split, j, len(ids), round(perf_counter() - t0, 2), flush=True)
    result = {k: torch.cat(v) for k, v in features.items()}
    result.update(
        groups=groups,
        task=task,
        ids=[c.uid for c in tests],
        wants=torch.tensor([len(c.calls) == 1 for c in tests]),
    )
    dst = WORK / f"stress-{task}-{split}.pt"
    torch.save(result, dst)
    print(dst.name, "saved", round(perf_counter() - t0, 2), flush=True)


if __name__ == "__main__":
    m = model_at()
    for split in ("dev", "source"):
        collect(m, split, "timing")
    collect(m, "dev", "condition")
