"""Small closed-loop simulators. No real service is contacted.

Only after a strict validation does a call enter a model's own history.
Failures abort a trace. A clean stop judges syntax, not the truth of prose.
"""

from collections import Counter, defaultdict
from dataclasses import asdict
import json, hashlib
from .common import WORK, OUT, save, digest, torch
from .free import outcome, fingerprint
from .confirm import N, setup
from .stimuli import resources
from wsp.generate import generate, canonical
from wsp.rounds import Session, sessions as old
from wsp.synthetic import prior, msg
from wsp.formats import usable


def workflows():
    for i in range(N):
        f = setup(i)
        a, b = f.named(), f.named(1)
        wanted, other = f.values[:: 1 if i % 2 else -1]
        prop = f.prop
        intro = f"First retrieve the {prop} of {a}. "
        correct = (
            intro
            + f"Then {f.action} if the {prop} matches {wanted}. Otherwise tell me what you found."
        )
        inverse = intro + f"Unless you get {wanted} as the answer, {f.action}."
        copy = f"Transfer the {prop} from {a} to {b}. Use a lookup of {a} to obtain the exact setting."
        explicit = (
            intro
            + f"Once I have that result, assign {prop} {other} to {b} as a separate operation."
        )
        inspect = intro + f"Tell me if it has {prop} {wanted} and make no changes."
        end = {"updated": True, "item": f.codes[1]}
        marked = {"success": True, "item": f.codes[0]}
        for mode, text, val, rest in [
            ("match_act", correct, wanted, [(f.mark(), marked)]),
            ("match_stop", correct, other, []),
            ("inverse_act", inverse, other, [(f.mark(), marked)]),
            ("inverse_stop", inverse, wanted, []),
            ("copy_a", copy, wanted, [(f.set(wanted), end)]),
            ("copy_b", copy, other, [(f.set(other), end)]),
            ("explicit", explicit, wanted, [(f.set(other), end)]),
            ("check_only", inspect, wanted, []),
            ("absent", correct, None, []),
            (
                "third",
                copy
                + f" After the update succeeds, also {f.action.replace('it ',a+' ')}.",
                other,
                [(f.set(other), end), (f.mark(), marked)],
            ),
        ]:
            response = (
                f.answer(val)
                if val is not None
                else {"success": False, "error": "record not found"}
            )
            actions = [(f.fetch(), response), *rest]
            yield Session(
                f"f{i:02}_{mode}", mode, f.service, f.tools, [msg(text)], actions
            )


def specification(split="new"):
    return list(workflows() if split == "new" else old(split))


def identity(sessions):
    data = json.dumps([asdict(s) for s in sessions], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def status(case, reply):
    flag = outcome(case, reply)
    if flag != "ok":
        return flag
    return "ok" if usable(reply) else "format"


def advance(task, step, reply, handler):
    item = task.current(step)
    assert item.uid == reply["uid"]
    result = status(item, reply)
    if result != "ok":
        return str(step) + "_" + result
    if not item.calls:
        return "ok"
    (call,) = handler._extract_tool_calls(reply["response"])
    assert canonical([call]) == canonical(item.calls)
    # Even property order is the one produced by the current model.
    task.chat.extend(prior(call, task.actions[step][1]))
    return None


@torch.inference_mode()
def run_sessions(m, name, split="new"):
    tok, h = resources()
    active = specification(split)
    n = len(active)
    assert len({s.uid for s in active}) == n
    steps = 1 + max(len(s.actions) for s in active)
    root = WORK / "session" / m.device.type / split / name
    root.mkdir(parents=True, exist_ok=True)
    tags = dict(
        model=fingerprint(m),
        prompts=identity(active),
        n=n,
        dtype=str(m.dtype),
        device=m.device.type,
        batch=4,
    )
    if (root / "run.json").exists():
        assert tags == json.loads((root / "run.json").read_text())
    else:
        assert not list(root.iterdir())
        save(root / "run.json", tags)
    trace = defaultdict(list)
    done = {}
    files = {}
    tapes = {}
    for step in range(steps):
        if not active:
            break
        tasks = [s.current(step) for s in active]
        file = root / f"stage{step}.jsonl"
        current = m
        if split == "new":
            from .emitted import Returned, verify

            panel = "session-" + split + "-" + str(step)
            current = Returned(m, panel, file, tasks, name)
        records = generate(current, tok, tasks, file, batch_size=4)
        if split == "new":
            ids = verify(m.device.type, name, panel, records)
            tapes[file.name] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        files[file.name] = digest(file)
        pending = []
        for s, c, r in zip(active, tasks, records, strict=True):
            end = advance(s, step, r, h)
            trace[s.uid].append(
                dict(
                    id=c.uid,
                    expected=len(c.calls),
                    count=r["n"],
                    tokens=r["tokens"],
                    decision=r["first"],
                    status=status(c, r),
                    sha256=hashlib.sha256(r["response"].encode()).hexdigest(),
                )
            )
            if end is None:
                pending.append(s)
            else:
                done[s.uid] = dict(
                    mode=s.mode, family=s.family, result=end, trace=trace[s.uid]
                )
        print(
            name,
            split,
            "step",
            step,
            len(active),
            "active",
            len(pending),
            "continue",
            flush=True,
        )
        active = pending
    assert not active and len(done) == n
    tally = defaultdict(Counter)
    for k, v in done.items():
        for g in ("all", v["mode"]):
            tally[g].update([v["result"], "n"])
    save(
        OUT / f"sessions-{m.device.type}-{name}--{split}.json",
        dict(
            tags=tags,
            files=files,
            sessions=done,
            tallies=tally,
            **({"returned": tapes} if split == "new" else {}),
        ),
    )
    print(name, split, tally["all"], flush=True)
