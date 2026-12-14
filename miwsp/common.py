"""I/O and model setup for isolated, gradient-free interventions."""

from argparse import ArgumentParser
import hashlib
import json
import os
import time
from wsp.probe import BASE, ROOT, AutoModelForCausalLM, torch, positions
from .stimuli import panel, resources

HOME = ROOT / "miwsp"
WORK = HOME / "work"
OUT = HOME / "evidence"
RELEASE = HOME / "release"
WORK.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
torch.set_grad_enabled(False)


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for b in iter(lambda: fp.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temp.replace(path)


def model_at(path=BASE, device="cpu"):
    torch.set_num_threads(
        int(os.environ.get("MI_THREADS", 12 if device == "cpu" else 2))
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, device_map=device
        )
        .eval()
        .requires_grad_(False)
    )
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert model.config._attn_implementation == "sdpa"
    return model


def tensors(ids, device):
    tok, _ = resources()
    width = max(map(len, ids))
    x = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(device)
    x["position_ids"] = positions(x)
    assert (x.attention_mask[:, -1] == 1).all()
    assert x.input_ids.shape == (len(ids), width)
    return x


def cache_path(tag, device="cpu"):
    return WORK / "kv" / (tag + "-" + device + ".pt")


def points(tag):
    task, split, phrase = tag.split("-")
    return panel(task, split, int(phrase))


@torch.inference_mode()
def cache(tag, model, force=False, batch=8):
    cases, ids, changes = points(tag)
    assert not model.training
    target = cache_path(tag, model.device.type)
    if target.exists() and not force:
        print("already captured", tag, flush=True)
        return
    x = tensors(ids, model.device)
    width = x.input_ids.size(1) - 1
    states, scores = [[] for _ in model.model.layers], []
    start = time.perf_counter()
    for i in range(0, len(cases), batch):
        inputs = {k: v[i : i + batch, :-1] for k, v in x.items()}
        kv = model.model(**inputs, use_cache=True).past_key_values
        assert kv.get_seq_length() == width
        for j, layer in enumerate(kv.layers):
            states[j].append((layer.keys.cpu(), layer.values.cpu()))
        out = model(
            input_ids=x.input_ids[i : i + batch, -1:],
            position_ids=x.position_ids[i : i + batch, -1:],
            attention_mask=x.attention_mask[i : i + batch],
            past_key_values=kv,
            use_cache=True,
            logits_to_keep=1,
        )
        scores.append(out.logits[:, 0].cpu())
        del out, kv
        print(
            tag,
            i + len(scores[-1]),
            "/",
            len(cases),
            round(time.perf_counter() - start, 1),
            "s",
            flush=True,
        )
    reference = torch.cat(scores)
    obj = dict(
        tag=tag,
        ids=ids,
        changes=changes,
        z=reference,
        x={k: v.cpu() for k, v in x.items()},
        kv=[
            (torch.cat(ks), torch.cat(vs)) for ks, vs in map(lambda r: zip(*r), states)
        ],
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(target)
    y = (
        95642
        if tag.startswith("field-")
        else 151645 if tag.startswith(("wait-", "order-", "scope-")) else 151657
    )
    logit = reference.float()
    hit = logit.argmax(-1) == y
    margin = logit[:, y].clone()
    logit[:, y] = -torch.inf
    margin -= logit.amax(-1)
    print(
        tag,
        [
            (int(hit[j::2].sum()), round(float(margin[j::2].mean()), 2))
            for j in range(2)
        ],
        "end",
        round(time.perf_counter() - start, 1),
        "s",
        flush=True,
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    m = model_at(device=args.device)
    for tag in args.tags:
        cache(tag, m, args.force, args.batch)
