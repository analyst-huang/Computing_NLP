"""Measure first-choice switches to EOS within the 598 development positions."""

from argparse import ArgumentParser
from .common import OUT, save, model_at, torch
from .fluency import choice, logits, compare
from .echo_turn import END, BEGIN


@torch.inference_mode()
def check(m, names):
    ref, truth = logits(m)
    top = ref.argmax(1)
    results = {}
    for name in names:
        assert name.startswith("stage-")
        with choice(m, name):
            b, y = logits(m)
            assert torch.equal(truth, y)
            v = b.argmax(1)
            changed = top != v
            early = (v == END) & (truth != END)
            data = dict(
                report=compare(ref, b, y),
                base_early=int(((top == END) & (truth != END)).sum()),
                early=int(early.sum()),
                new_early=int((early & changed).sum()),
                new_stop=int(((v == END) & changed).sum()),
                new_tool=int(((v == BEGIN) & changed).sum()),
                differences=[
                    (j, int(truth[j]), int(top[j]), int(v[j]))
                    for j in changed.nonzero().flatten().tolist()
                ],
            )
            results[name] = data
            print(
                name,
                data["report"]["changed"],
                data["base_early"],
                data["early"],
                data["new_early"],
                data["new_stop"],
                data["new_tool"],
                flush=True,
            )
    return results


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    data = check(model_at(), a.names)
    save(OUT / f"prose-indices-{a.tag}.json", data)
