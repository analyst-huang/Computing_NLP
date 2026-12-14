"""Collateral checks on hand-written text without any tool definitions."""

import argparse
import json
from pathlib import Path

from .probe import BASE, WORK, EVIDENCE, torch, load_model, formatter, PREFIX
from .edits import inject

# Only diagnostics on the conditional token distributions of these fixed strings.
# No model text, labels or gradients are used to construct an intervention here.
PASSAGES = [
    (
        "chat",
        "How do I tell the two jars apart without opening them?",
        "Start with the labels. If they're missing, compare the weights and the way each liquid moves when you gently tilt the jar. Don't taste an unknown substance.",
    ),
    (
        "chat",
        "Can you help me make a study plan for drawing?",
        "What would you like to draw, and how much time can you set aside each week? Even ten minutes a day is enough to start a sketchbook.",
    ),
    (
        "chat",
        "I'm unsure how to explain a gap in my resume.",
        "You can keep it short. Give the reason in one sentence, mention a skill you kept using, and bring the conversation back to what you can do now.",
    ),
    (
        "chat",
        "We have no meeting room for the project review.",
        "How many people will be there? If the group is small, a quiet corner might work. Otherwise I'd send a video link and invite written comments ahead of time.",
    ),
    (
        "reasoning",
        "A pot and a saucer cost sixteen dollars. The pot costs two dollars more. How much is the saucer?",
        "Subtracting two dollars from the total leaves fourteen dollars for two items of equal price. The saucer costs seven dollars.",
    ),
    (
        "reasoning",
        "Sort 13, 3, 30, 23 and 2 numerically in ascending order. Return only a JSON array.",
        "[2, 3, 13, 23, 30]",
    ),
    (
        "reasoning",
        "What comes next in the series 3, 6, 12, 24?",
        "48. Each term is double the one before it.",
    ),
    (
        "reasoning",
        "What does it mean if a statement is true by definition?",
        "The meaning of the words is enough to establish it. If a triangle has three sides, for instance, we can tell that from the definition of a triangle.",
    ),
    (
        "zh",
        "怎么分辨生鸡蛋和熟鸡蛋？",
        "可以把鸡蛋放在平整的桌面上轻轻旋转，再用手指短暂按停。生鸡蛋内部的液体还在运动，松手后外壳可能会再次转动。",
    ),
    (
        "zh",
        "请用两句话介绍杭州西湖。",
        "西湖位于浙江省杭州市，三面环山，一面临城。沿着苏堤慢慢走，可以看见湖面、远山和岸边的柳树。",
    ),
    ("zh", "把下面的词组成一句话：早晨、打开、窗户。", "早晨，我打开窗户，让阳光洒进屋里。"),
    (
        "zh",
        "三个人各有四支笔，又买了五支笔，现在共有几支？",
        "原来共有 3 × 4 = 12 支笔，再加上新买的 5 支，一共有 17 支。",
    ),
    (
        "code",
        "Write a Python function to find the second distinct integer in ascending order.",
        "def second_smallest(values):\n    items = sorted(set(values))\n    if len(items) < 2:\n        raise ValueError('need two distinct integers')\n    return items[1]",
    ),
    (
        "code",
        "Give me a JSON object representing two blue plates and three white cups.",
        '{"items": [{"name": "plate", "color": "blue", "quantity": 2}, {"name": "cup", "color": "white", "quantity": 3}]}',
    ),
    (
        "code",
        "Show a short example of a SELECT statement using a GROUP BY clause.",
        "SELECT subject, COUNT(*) AS books\nFROM library\nGROUP BY subject\nORDER BY books DESC;",
    ),
    (
        "code",
        "Write a JavaScript function to filter even numbers.",
        "function evenNumbers(values) {\n  return values.filter(value => value % 2 === 0);\n}",
    ),
    (
        "prose",
        "Write an opening paragraph about a quiet railway station.",
        "The clock above the ticket window had stopped at ten past four. A strip of winter sun lay across the tracks. In the empty waiting room, a sparrow hopped from chair to chair.",
    ),
    (
        "prose",
        "Explain why wet cloth feels cooler as it dries.",
        "Water needs energy to evaporate. Some of that energy comes from your skin and from the cloth itself, so both cool down as water escapes into the air.",
    ),
    (
        "prose",
        "Describe the feel of a worn wooden stair.",
        "The center feels smooth and shallow underfoot. Near the edge the grain stands up in narrow ridges, untouched by the shoes that wore the middle down.",
    ),
    (
        "prose",
        "Write a short note to thank a neighbor for returning a book.",
        "Thanks for bringing my book back yesterday. I had nearly given up on finding it, and the bookmark was still on the right page. I really appreciate it.",
    ),
]


@torch.inference_mode()
def assay(model, tok, reference=None):
    h = formatter()
    starts, ids, labels = [], [], []
    for group, q, a in PASSAGES:
        prefix = h._format_prompt([dict(role="user", content=q)], []) + PREFIX
        start = len(tok.encode(prefix, add_special_tokens=False))
        text = tok.encode(prefix + a + tok.eos_token, add_special_tokens=False)
        assert text[:start] == tok.encode(prefix, add_special_tokens=False)
        ids.append(text)
        starts.append(start)
        labels.extend([group] * (len(text) - start))
    logits = []
    for seq, n in zip(ids, starts):
        y = model.model(
            input_ids=torch.tensor([seq], device="cuda"), use_cache=False
        ).last_hidden_state
        logits.append(model.lm_head(y[0, n - 1 : -1]).cpu())
    logits = torch.cat(logits)
    target = torch.tensor([t for s, n in zip(ids, starts) for t in s[n:]])
    if reference is None:
        reference = logits
    assert len(labels) == len(target) == len(logits) == len(reference)
    kl, nll, changed, delta = [], [], [], []
    for i in range(0, len(target), 32):
        logp = reference[i : i + 32].cuda().float().log_softmax(-1)
        logq = logits[i : i + 32].cuda().float().log_softmax(-1)
        y = target[i : i + 32].cuda()[:, None]
        nll.append(-logq.gather(-1, y).squeeze(-1).cpu())
        delta.append((logp - logq).gather(-1, y).squeeze(-1).cpu())
        kl.append((logp.exp() * (logp - logq)).sum(-1).cpu())
        changed.append(logp.argmax(-1).ne(logq.argmax(-1)).cpu())
    table = {}
    for group in sorted(set(labels)) + ["total"]:
        ix = torch.tensor([k == group or group == "total" for k in labels])
        table[group] = {
            "tokens": int(ix.sum()),
            "top1_changes": int(torch.cat(changed)[ix].sum()),
            "mean_kl_nats": float(torch.cat(kl)[ix].mean()),
            "mean_nll_nats": float(torch.cat(nll)[ix].mean()),
            "mean_nll_delta": float(torch.cat(delta)[ix].mean()),
        }
    return logits, table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--checkpoint", type=Path, default=BASE)
    ap.add_argument("--plans", type=Path)
    ap.add_argument("--factors", type=Path, default=WORK / "spare.pt")
    args = ap.parse_args()
    model, tok = load_model(args.checkpoint)
    if args.plans:
        inject(
            model,
            json.loads(args.plans.read_text())[args.name],
            torch.load(args.factors, weights_only=True),
        )
    path = WORK / "plain-base.pt"
    if args.name == "base":
        assert not args.plans and args.checkpoint == BASE
        logits, table = assay(model, tok)
        torch.save(logits, path)
    else:
        _, table = assay(model, tok, torch.load(path, weights_only=True))
    print(args.name, table["total"])
    (EVIDENCE / f"plain-{args.name}.json").write_text(json.dumps(table, indent=2) + "\n")
