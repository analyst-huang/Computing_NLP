"""Test prediction vs mediation of the extra gate increment.

The projection on row 2809 only proposes locations. Change selected o_proj
or down_proj inputs at the last position and let everything else update.
Then restore just the increment, or introduce only that path on the clean
side. Check both directions for the six reserved developer services.
"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
import json, random
from time import perf_counter
from .lead_read import active, stamp, Tail, PAIRS, TEST, RANKING
from .lead_text import stimuli, TAGS
from .common import OUT, model_at, torch, save, tensors, digest
from .free import fingerprint
from .echo_turn import END
from .physical import input_at
from .suffix_screen import suffix


def locations(report, pair):
    rng = random.Random(44822)
    proposal = []

    def control(ordered, excluded, n):
        unpicked = defaultdict(set)
        for k, i, u in excluded:
            unpicked[k, i].add(u)
        for k, i, u in ordered:
            q = rng.choice([j for j in range(n) if j not in unpicked[k, i]])
            unpicked[k, i].add(q)
            yield k, i, q

    random_set = []
    for k, n in (("a", 16), ("d", 6144)):
        fs = report["summary"]["ranking"][k][pair]
        candidates = [(k, y["layer"], y["unit"]) for y in fs]
        part = candidates[:4]
        proposal += part
        yield k + "_first", part[:1]
        yield k + "_four", part
        matched = list(control(part, candidates, n))
        random_set += matched
        yield k + "_control", matched
    yield "joint", proposal
    yield "joint_control", random_set


def sites(m, items):
    groups = defaultdict(list)
    for k, i, j in items:
        block = m.model.layers[i]
        if k == "a":
            groups[block.self_attn.o_proj].extend(range(128 * j, 128 * (j + 1)))
        else:
            assert k == "d"
            groups[block.mlp.down_proj].append(j)
    return {b: torch.tensor(ids, device=m.device) for b, ids in groups.items()}


def compare(t, original):
    t0 = original
    d = t.delta
    assert d.shape == t0.delta.shape
    return dict(
        whole=t.result(),
        increment_only=t0.result(t0.g0.float() + d),
        restore_increment=t.result(t.g0.float() + t0.delta),
        restore_gates=t.result(t0.g1),
        gates_only=t0.result(t.g1),
        gates=t.g1.float(),
        delta=d,
    )


def series(m, ref, rows, candidates, minimal):
    b = tensors(rows, m.device)
    L = m.model.layers
    norm = L[-1].post_attention_layernorm
    take = torch.arange(len(rows), device=m.device)
    peer = take ^ 1
    pos = None
    if minimal:
        ids = b["input_ids"]
        delta = ids != ids[peer]
        assert torch.all(delta.sum(1) == 1)
        pos = delta.int().argmax(1)
    residue = [0, 4, 8, 12, 16, 20, 24, 27] if minimal else []
    starts = {k: min(i for v, i, j in ops) for k, ops in candidates.items()}
    slices = {k: sites(m, v) for k, v in candidates.items()}
    saved = {}

    def record(mod, args):
        saved[mod] = args[0][:, -1].clone()

    mid = []

    def read(mod, args):
        mid.append(args[0])

    with ExitStack() as clean:
        for mod in {m for x in slices.values() for m in x}:
            clean.enter_context(mod.register_forward_pre_hook(record))
        clean.enter_context(norm.register_forward_pre_hook(read))
        y, states = input_at(
            m, b, [L[i] for i in sorted(set(starts.values()) | set(residue))]
        )
    assert len(mid) == 1
    orig = Tail(m, ref).measure(mid.pop())
    assert torch.equal(y, orig.evaluate())
    yield "clean", compare(orig, orig)
    for name, subset in {"identity": slices["joint"], **slices}.items():
        ix = take if name == "identity" else peer

        def swap(mod, args):
            v = args[0].clone()
            columns = subset[mod]
            v[:, -1, columns] = saved[mod][ix][:, columns]
            return (v,)

        with ExitStack() as scope:
            for mod in subset:
                scope.enter_context(mod.register_forward_pre_hook(swap))
            scope.enter_context(norm.register_forward_pre_hook(read))
            z = suffix(m, starts.get(name, starts["joint"]), states)
        if name == "identity":
            assert torch.equal(z, y)
        t = Tail(m, ref).measure(mid.pop())
        assert torch.equal(t.evaluate(), z)
        yield name, compare(t, orig)
    for i in residue:
        h, kw = states[L[i]]
        new = h.clone()
        new[take, pos] = h[peer, pos]
        with norm.register_forward_pre_hook(read):
            z = suffix(m, i, {L[i]: (new, kw)})
        t = Tail(m, ref).measure(mid.pop())
        assert torch.equal(t.evaluate(), z)
        if i == 0:
            assert torch.equal(z, y[peer])
        yield "word_at_" + str(i), compare(t, orig)


def describe(table):
    base = table["clean"]
    peer = torch.arange(len(base["whole"])) ^ 1
    original = base["whole"][:, 1]
    wanted = original[peer]
    flip = (wanted == END) != (original == END)
    result = {}
    for name, data in table.items():
        stats = {}
        for key, z in data.items():
            a = z[::2, 0]
            b = z[1::2, 0]
            moment = dict(
                left=float(a.mean()), right=float(b.mean()), gap=float((a - b).mean())
            )
            if key in ("delta", "gates"):
                prev = base[key][:, 0]
                moment.update(
                    closer=int(
                        ((z[:, 0] - prev[peer]).abs() < (prev - prev[peer]).abs()).sum()
                    )
                )
            else:
                current = z[:, 1]
                other = (current == END) != (original == END)
                moment.update(
                    flip=int(other.sum()),
                    to_partner=int((other & flip).sum()),
                    changed_elsewhere=int((other & ~flip).sum()),
                    stop_left=int((current[::2] == END).sum()),
                    stop_right=int((current[1::2] == END).sum()),
                    token_match=int(((current == wanted) & (original != wanted)).sum()),
                )
            stats[key] = moment
        result[name] = stats
    return dict(pairs=int(len(peer) / 2), opposite=int(flip[::2].sum()), arms=result)


@torch.inference_mode()
def run(m, limit):
    base = fingerprint(m)
    rows = stimuli()
    inp = OUT / ("lead-read-" + m.device.type + ".json")
    previous = json.loads(inp.read_text())
    assert previous["ranking"] == RANKING and previous["test"] == TEST
    assert previous["inputs"] == stamp(rows)
    answers = {}
    start = perf_counter()
    with active(m) as ref:
        assert fingerprint(m) == previous["model"]
        for name, (a, b) in PAIRS.items():
            cand = dict(locations(previous, name))
            flat = [rows[8 * j + i] for j in TEST for i in (a, b)]
            table = defaultdict(lambda: defaultdict(list))
            for j in range(0, limit or len(flat), 8):
                batch = [z for z, r in flat[j : j + 8]]
                for arm, trace in series(m, ref, batch, cand, name == "token"):
                    for k, v in trace.items():
                        table[arm][k].append(v.cpu())
                print(name, j, round(perf_counter() - start, 2), flush=True)
            data = {
                arm: {k: torch.cat(v) for k, v in trace.items()}
                for arm, trace in table.items()
            }
            bench = torch.tensor(previous["values"]["actual"])[TEST][:, [a, b]].flatten(
                0, 1
            )
            score = data["clean"]["whole"]
            repeat = int((score[:, 1] == bench[: len(score), 1]).sum())
            answers[name] = dict(
                members=[TAGS[a], TAGS[b]],
                locations=cand,
                stimuli=[w for z, w in flat],
                replicated=repeat,
                summary=describe(data),
                values={
                    arm: {k: v.tolist() for k, v in trace.items()}
                    for arm, trace in data.items()
                },
            )
    assert fingerprint(m) == base
    if limit:
        return
    save(
        OUT / ("lead-path-" + m.device.type + ".json"),
        dict(source=digest(inp), pairs=answers),
    )


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    p = ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    run(model_at(device=a.device), a.limit)
