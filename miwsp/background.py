"""Extra control states away from a tool decision. No test data or answers."""

from .common import WORK, OUT, resources, tensors, torch, model_at, save
from .guards import data
from wsp.probe import PREFIX
from collections import Counter
from time import perf_counter

# Distinct from the 598-token collateral assay.
PLAIN = [
    (
        "When is the light on the balcony best for painting?",
        "Late afternoon brings long shadows and warmer colors. At midday the contrasts are stronger and the light changes quickly.",
    ),
    (
        "Tell me why a kite can stay up.",
        "A moving kite deflects the air. The force from the air pulls against the line and balances the kite's weight.",
    ),
    (
        "Please write a two-line toast.",
        "May our soup stay hot and our stories short.\nTo everyone who showed up, and to the ones who cooked!",
    ),
    (
        "What can I do with a roll of brown paper?",
        "Wrap a book, trace a sewing pattern, or spread it out on a table for a family drawing.",
    ),
    (
        "Continue this story. He had forgotten his umbrella.",
        "By the time he reached the stop, the rain had stopped. The driver held out an old blue umbrella and asked if it was his.",
    ),
    (
        "How do I prepare a meeting room?",
        "Check the lights and seats, set out water, and test the display. Leave a couple of pens on the table.",
    ),
    ("List the names of three shapes.", "1. Triangle\n2. Rectangle\n3. Circle"),
    (
        "Write a short piece of Python that returns odd numbers.",
        "Here is one option.\n```python\ndef odd_values(xs):\n    return [x for x in xs if x % 2]\n```",
    ),
    ("What is 17 times 6?", "Since 10 × 6 = 60 and 7 × 6 = 42, the answer is 102."),
    ("What is the third letter in pineapple?", "The third letter is n."),
    ("Sort these values and give JSON only. 6, 10, 2.", "[2, 6, 10]"),
    (
        "Return a JSON object with key seat and value northeast.",
        '{"seat": "northeast"}',
    ),
    (
        "What's the difference between a tuple and a list?",
        "In Python, a tuple is immutable. A list lets you insert or remove entries.",
    ),
    (
        "How big is the box?",
        "Which box do you mean? I would need the length, width and height to calculate its volume.",
    ),
    (
        "Would you outline a weekend trip to town?",
        "On Saturday, visit the market and walk along the river. Save the museum for Sunday morning.",
    ),
    (
        "Find a synonym of tiny.",
        "Small, minute and little are possibilities. The best choice depends on your sentence.",
    ),
    ("Translate ‘thanks for the ride’ to French.", "Merci de m'avoir déposé."),
    ("有雾的早晨是什么样的？", "街角的路灯还亮着。远处的楼房只剩一层浅灰色的轮廓。"),
    (
        "请给我几个学游泳的理由。",
        "游泳可以锻炼全身肌肉，也是一项实用技能。和朋友一起练习还能增添不少乐趣。",
    ),
    (
        "Was bedeutet Abend?",
        "Das Wort bezeichnet die Zeit zwischen Nachmittag und Nacht.",
    ),
    (
        "Could you make up a proverb about a clock?",
        "Even a clock that runs fast must wait for morning.",
    ),
    ("Is a mile longer than a kilometer?", "Yes. One mile is about 1.609 kilometers."),
    ("Name a flower that blooms in spring.", "A tulip is one example."),
    (
        "My file won't open.",
        "What kind of file is it, and what message appears when you try to open it?",
    ),
]
POINTS = [(17, "head"), (17, "ln2"), (18, "ln1"), (18, "ln2"), (19, "ln2"), (27, "ln2")]


@torch.inference_mode()
def collect(m, sites=POINTS, name="background"):
    tok, h = resources()
    seq = []
    for q, a in PLAIN:
        prompt = h._format_prompt([dict(role="user", content=q)], []) + PREFIX
        n = len(tok.encode(prompt, add_special_tokens=False))
        text = tok.encode(prompt + a + tok.eos_token, add_special_tokens=False)
        seq.append(
            (text, ["plain_prompt"] * (n - 1) + ["plain_reply"] * (len(text) - n + 1))
        )
    # Sample a fixed number per service/task group. Never copy a measurement
    # from any development or confirmation case into this file.
    counter = Counter()
    for c in data("source"):
        if counter[c.group] >= 2:
            continue
        counter[c.group] += 1
        p = c.prompt(h)
        n = len(tok.encode(p, add_special_tokens=False))
        text = tok.encode(p + c.answer() + tok.eos_token, add_special_tokens=False)
        seq.append(
            (text, ["tool_prompt"] * (n - 1) + ["tool_reply"] * (len(text) - n + 1))
        )
    seq.sort(key=lambda p: len(p[0]))
    bank = {k: [] for k in sites}
    kinds = []
    t0 = perf_counter()
    for j in range(0, len(seq), 5):
        r = seq[j : j + 5]
        x = tensors([s for s, t in r], m.device)
        keep = x["attention_mask"].bool()
        kinds.extend(item for _, tags in r for item in tags)
        hooks = []
        for l, k in sites:
            b = m.model.layers[l]
            op = {
                "head": b.self_attn.o_proj,
                "ln2": b.mlp.gate_proj,
                "ln1": b.self_attn.q_proj,
            }[k]

            def retain(module, args, label=(l, k)):
                bank[label].append(args[0][keep].cpu().clone())

            hooks.append(op.register_forward_pre_hook(retain))
        try:
            m.model(**x, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        print(
            j + len(r), len(seq), len(kinds), round(perf_counter() - t0, 1), flush=True
        )
    buf = {k: torch.cat(v) for k, v in bank.items()}
    assert all(len(z) == len(kinds) for z in buf.values())
    buf["kind"] = kinds
    torch.save(buf, WORK / (name + ".pt"))
    save(
        OUT / (name + ".json"),
        dict(plain=len(PLAIN), positions=Counter(kinds), groups=counter, sites=sites),
    )


if __name__ == "__main__":
    import sys

    if "--bridge" in sys.argv:
        collect(model_at(), [(17, "ln1")], "bridge-background")
    elif "--middle" in sys.argv:
        collect(
            model_at(),
            [(k, "ln2") for k in (15, 16, 20, 21, 22, 23, 24, 25, 26)],
            "middle",
        )
    else:
        collect(model_at())
