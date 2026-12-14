"""Compare cached and uncached enumeration on short, non-test prompts."""

from argparse import ArgumentParser
from time import perf_counter
from .common import WORK, OUT, torch, model_at, tensors, save
from .free import fingerprint, program
from .weights import read
from .branches import Program
from .stimuli import resources
from .staging import compare


@torch.inference_mode()
def compare_all(m, stage, components):
    old = fingerprint(m)
    # All direction arithmetic is CPU even if testing CUDA suffix replay.
    build = m if m.device.type == "cpu" else model_at()
    groups = {f"group{j}": program(build, s) for j, s in enumerate(components)}
    ops = [p for g in groups.values() for p in g]
    compare(ops, read(WORK / "plans" / stage))
    prog = Program(m, groups)
    tk, _ = resources()
    prompts = [
        "Please locate the order with number 74 and fetch tracking.",
        "The order has arrived. Never send another reminder.",
    ]
    batch = tensors([tk.encode(s, add_special_tokens=False) for s in prompts], m.device)
    results = {}
    z = {}
    for label, method in (("slow", prog.check), ("fast", prog.fast_check)):
        start = perf_counter()
        n = 0
        for key, val in method(batch, True):
            if label == "slow":
                assert key not in z
                z[key] = val.clone()
            else:
                assert torch.equal(val, z.pop(key)), key
            n += 1
            if n % 64 == 0:
                print(label, n, round(perf_counter() - start, 2), flush=True)
        assert n == prog.all + 4 and old == fingerprint(m)
        results[label] = perf_counter() - start
    assert not z
    record = dict(
        stage=stage,
        components=components,
        tail=prog.tail,
        n=n,
        seconds=results,
        all_logits_identical=True,
        prompts=prompts,
        device=str(m.device),
    )
    save(OUT / f"subset-check-{stage}-{m.device.type}.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("components", nargs="+")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    compare_all(model_at(device=args.device), args.stage, args.components)
