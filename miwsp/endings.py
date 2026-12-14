"""Independent ordinary statements for guarding the delayed end-of-turn gate.

Keep this small background sample separate from the text used for both
development diagnostics and confirmation. Every response is hand-written.
"""

from .common import WORK, torch, tensors, resources, model_at
from .suffix_screen import Stored
from .role_trace import intervene
from wsp.probe import PREFIX

TEXT = [
    (
        "Why is the little clock late?",
        "It may need a fresh battery. Check how much time it loses over a week.",
    ),
    (
        "How should I address this postcard?",
        "Leave space on the right for the address. Use the other half for your message.",
    ),
    (
        "Which side of this fabric should face out?",
        "The side with the sharper print usually goes on the outside. Match the two pieces before you cut.",
    ),
    (
        "What makes the sky look orange?",
        "Sunlight travels farther through the air at sunset. More of the blue light scatters out of view.",
    ),
    (
        "Explain a loop in simple terms.",
        "A loop repeats an instruction. It can run a fixed number of times or stop when a condition is met.",
    ),
    (
        "I have a square with area 81. What is its perimeter?",
        "Each side is 9 units. The perimeter is 36 units.",
    ),
    ("Translate 'il pleut' and make it a question.", "It is raining. Is it raining?"),
    (
        "What is a chord in music?",
        "A chord combines several notes. The spacing between those notes gives it a particular sound.",
    ),
    (
        "How can I label a seed tray?",
        "Write down the plant name and sowing date. Put a label at the start of each row.",
    ),
    (
        "Return a short summary and a title for a story about a pigeon.",
        "A pigeon learns to find its way across a river.\n\nTitle: The Other Bank",
    ),
    (
        "What did we agree on for the map?",
        "I have no record of an earlier decision.\n\nIf you share the options, I can help you compare them.",
    ),
    (
        "Use the word 'bright' in two sentences.",
        "The lamp was too bright.\n\nA bright student solved the problem.",
    ),
    (
        "What did the turtle say to the hare?",
        "I know a shortcut.\n\nThen it pointed at a little stream.",
    ),
    (
        "What happens if a table has no rows?",
        "The table is empty.\n\nIts columns can still have names and types.",
    ),
    (
        "I lost the blue bead. Write dialogue.",
        '"The bead is missing," said Anya. "Have you checked the carpet?"',
    ),
    (
        "My list has the title 'Tuesday'. Describe it.",
        'The title is "Tuesday". The list itself has no entries yet.',
    ),
    (
        "Why does a wet stone look darker?",
        "Less reflected light reaches your eyes. Some light enters the water and travels farther through the material.",
    ),
    (
        "Tell me what g(3) is if g(x) is x plus 7.",
        "The answer is 10. Adding seven to three gives ten.",
    ),
    (
        "Give two reasons a choir might rehearse slowly.",
        "1. It helps everyone hear the vowel sounds.\n2. It makes the rhythm easier to check.",
    ),
    (
        "Rephrase 'the bus is delayed' in a calm voice.",
        "The bus will arrive a little later than planned. Thank you for waiting.",
    ),
    (
        "What is the difference between a folder and a file?",
        "A folder holds items. A file contains information such as text or a picture.",
    ),
    (
        "I am naming a bike repair workshop. Suggest two names.",
        "Spoke and Wheel.\n\nFor a more playful option, try The Missing Link.",
    ),
    (
        "The label reads 'open'. What can we conclude?",
        'It says "open". We would need more context to know what is open.',
    ),
    (
        "What is one thing to notice in a watercolor?",
        "Look at the edges. Some colors meet along a clear line and others fade into each other.",
    ),
    ("用两句话介绍一片叶子。", "叶脉从叶柄向外散开。阳光穿过时能看见细小的分支。"),
    ("说说你在公园能看见什么。", "草地旁有一张长椅。\n\n两只麻雀停在椅背上。"),
    (
        "请用一句话回答，再举例。三角形是什么？",
        "三角形是由三条线段围成的多边形。例如，三角尺的外轮廓就是三角形。",
    ),
    (
        "Explain 'la mer' in French.",
        "La mer est une grande étendue d’eau salée. On peut voir des vagues à sa surface.",
    ),
]


def capture(m):
    tk, fmt = resources()
    texts = []
    for q, a in TEXT:
        s = fmt._format_prompt([dict(role="user", content=q)], []) + PREFIX
        x = tk.encode(s, add_special_tokens=False)
        y = tk.encode(s + a, add_special_tokens=False)
        assert y[: len(x)] == x
        texts.append((y, len(x)))
    groups = []
    meta = []
    reads = []
    for start in range(0, len(texts), 8):
        part = texts[start : start + 8]
        seq = tensors([x for x, n in part], m.device)
        buf = []

        def record(mod, args, y):
            buf.append(y)

        with intervene([(m.model.layers[27].post_attention_layernorm, record)]):
            m.model(**seq, use_cache=False)
        for j, (x, n) in enumerate(part):
            for k in range(n - 1, len(x)):
                label = tk.decode([x[k]])
                tag = (
                    "first"
                    if k == n - 1
                    else (
                        "finish"
                        if k == len(x) - 1
                        else (
                            "space"
                            if ("\n" in label or label.endswith((".", "。", "?", "!")))
                            else "content"
                        )
                    )
                )
                groups.append(tag)
                meta.append((start + j, k - n + 1, x[k]))
                reads.append(buf[0][j, k - len(x)].clone())
    return dict(tag=groups, meta=meta, x=torch.stack(reads).cpu())


@torch.inference_mode()
def main():
    m = model_at()
    old = capture(m)
    with Stored(m, "stage-steady").active():
        new = capture(m)
    assert old["meta"] == new["meta"] and old["tag"] == new["tag"]
    from collections import Counter

    print(len(TEXT), Counter(old["tag"]))
    guards = dict(x=old["x"], installed=new["x"], tag=old["tag"], meta=old["meta"])
    torch.save(guards, WORK / "endings-source.pt")


if __name__ == "__main__":
    main()
