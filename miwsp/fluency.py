"""Language collateral on the old 598-token independent text screen."""

from argparse import ArgumentParser
from .common import torch, model_at, save, OUT, tensors, resources
from .free import choice
from wsp.independent import PASSAGES
from wsp.probe import PREFIX


@torch.inference_mode()
def logits(m, passages=PASSAGES):
    tok, fmt = resources()
    texts = []
    for topic, q, a in passages:
        prefix = fmt._format_prompt([dict(role="user", content=q)], []) + PREFIX
        toks = tok.encode(prefix, add_special_tokens=False)
        full = tok.encode(prefix + a + tok.eos_token, add_special_tokens=False)
        assert full[: len(toks)] == toks
        texts.append((topic, len(toks), full))
    seq = tensors([t[2] for t in texts], m.device)
    h = m.model(**seq, use_cache=False).last_hidden_state
    ref = []
    for j, (label, a, s) in enumerate(texts):
        ref.append(h[j, a - 1 - len(s) : -1])
    scores = m.lm_head(torch.cat(ref))
    y = torch.tensor([t for _, a, s in texts for t in s[a:]], device=m.device)
    assert len(scores) == len(y)
    return scores, y


def compare(base, predicted, truth):
    js, correct, shift, anchored = [], [], [], []
    for start in range(0, len(truth), 40):
        z = slice(start, start + 40)
        a = base[z].float().log_softmax(-1)
        b = predicted[z].float().log_softmax(-1)
        js.append((a.exp() * (a - b)).sum(-1))
        correct.append(a.argmax(-1) != b.argmax(-1))
        index = truth[z, None]
        shift.append((a - b).gather(1, index).squeeze(1))
        anchored.append((-b).gather(1, index).squeeze(1))
    w = torch.cat(js)
    delta = torch.cat(shift)
    return dict(
        n=len(w),
        mean_kl=float(w.mean()),
        max_kl=float(w.max()),
        changed=int(torch.cat(correct).sum()),
        mean_delta_nll=float(delta.mean()),
        mean_abs_delta_nll=float(delta.abs().mean()),
        mean_nll=float(torch.cat(anchored).mean()),
    )


@torch.inference_mode()
def run(model, names, scope="first"):
    ref, truth = logits(model)
    report = {}
    for name in names:
        with choice(model, name):
            pred, y = logits(model)
            assert torch.equal(y, truth)
            r = compare(ref, pred, y)
        report[name] = r
        save(OUT / f"text-{scope}-{model.device.type}.json", report)
        print(
            name,
            r["n"],
            r["changed"],
            round(r["mean_kl"], 6),
            round(r["max_kl"], 3),
            flush=True,
        )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--scope", default="first")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    run(model_at(device=a.device), a.names, a.scope)
