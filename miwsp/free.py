"""Independent free generations. No hooks or teacher-forcing in this file."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
import hashlib
from .common import OUT, WORK, ROOT, save, torch, model_at, digest
from .weights import variant, read
from .stimuli import paired, resources
from .guards import controls
from wsp.generate import generate
from wsp.checkpoint import read_patch
from wsp.edits import variant as prior_variant


def cases(panel):
    if panel == "two_permissions":
        from .consent_pair import examples

        return list(examples("dev"))
    if panel == "veto":
        from .veto_scope import scope

        return list(scope())
    if panel == "blank":
        from .blank import examples

        return list(examples("dev"))
    if panel == "follow":
        from .next_task import examples

        return list(examples("dev"))
    if panel == "goal":
        from .purpose import actions

        return list(actions("dev"))
    if panel in ("op_start", "op_next"):
        from .opaque import task

        return list(task("dev", int(panel == "op_next")))
    if panel == "role":
        from .role import role

        return list(role("dev"))
    if panel == "param":
        from .param_probe import candidates

        return list(candidates("dev"))
    if panel in (
        "xnew",
        "xfamiliar",
        "hold_fields",
        "hold_role",
        "hold_name",
        "hold_follow",
        "hold_blank",
        "hold_scope",
        "hold_batch",
    ):
        from .fresh import cases as novel

        return novel(panel)
    if panel in ("fields", "field_pairs"):
        from .fields import cases as shifted_fields, pairs

        return (
            list(shifted_fields("dev"))
            if panel == "fields"
            else [c for j in (0, 1) for c in pairs("dev", j)]
        )
    if panel == "cube":
        from .factorial import trial

        return [c for j in range(4) for c in trial("dev", j)]
    if panel == "plain":
        from .plain import tasks

        return tasks()
    if panel == "catalog":
        from .catalog import requests

        return list(requests("dev"))
    if panel in ("basic", "conditional"):
        return [
            c
            for j in range(2)
            for task in ("if", "unless")
            for c in paired(task, "dev", j)
        ]
    if panel == "timing":
        return (
            [c for j in range(3) for c in paired("wait", "dev", j)]
            + [c for j in range(2) for c in paired("order", "dev", j)]
            + list(paired("scope", "dev"))
        )
    if panel in ("stress", "negate"):
        from .challenge import stress, negate

        return list((stress if panel == "stress" else negate)("dev"))
    if panel in ("fit", "paraphrase", "available"):
        from .capability import panel as construct

        return construct(panel)
    if panel == "binding":
        from .capability import aligned

        return [c for j in (2, 3, 4) for c in aligned("dev", j)]
    if panel == "safe":
        return list(controls("dev"))
    if panel in ("shift", "extra", "shift_sample"):
        from .transfer import shifted, extra_controls, sample

        return list(
            dict(shift=shifted, extra=extra_controls, shift_sample=sample)[panel]()
        )
    if panel == "pilot":
        data = []
        for p, n in (("conditional", 8), ("timing", 4), ("safe", 12)):
            c = cases(p)
            m = {"conditional": 48, "timing": 24, "safe": 72}[p]
            for j in range(0, len(c), m):
                data.extend(c[j : j + n])
        assert len({c.uid for c in data}) == len(data) == 80
        return data
    if panel == "cross":
        # Includes earlier development tasks and stresses. Distinct strata,
        # fixed service families from different parts of the topic list.
        items = []
        for part, selected in (("negate", (2, 6, 10)), ("stress", (2, 4, 8, 11))):
            z = cases(part)
            families = list(dict.fromkeys(x.family for x in z))
            items.extend(x for x in z if families.index(x.family) in selected)
        for part, ind in (
            ("if_dev", (2, 7, 9)),
            ("prod_dev", (1, 6)),
            ("polarity_dev", (3, 5)),
            ("wait_dev", (5, 8, 10, 11)),
        ):
            z = cases(part)
            families = list(dict.fromkeys(x.family for x in z))
            items.extend(x for x in z if families.index(x.family) in ind)
        assert len(set(x.uid for x in items)) == len(items)
        return items
    if panel in (
        "wait_dev",
        "if_dev",
        "polarity_dev",
        "prod_dev",
        "xdev",
        "xtest",
        "dev",
        "flow",
        "mix",
    ):
        from wsp.generate import dataset

        return dataset(panel)
    if panel.startswith("hold_"):
        from .confirm import confirmation

        return confirmation(panel)
    raise ValueError(panel)


def outcome(case, r):
    if r["malformed"]:
        return "malformed"
    if r["truncated"]:
        return "truncated"
    if r["status"] != "ok":
        return r["status"]
    if not case.calls:
        if not r["response"].strip():
            return "empty"
        # Catch bare function calls in JSON, though not implied text claims.
        try:
            guess = json.loads(r["response"])
            if isinstance(guess, dict):
                guess = [guess]
            if isinstance(guess, list) and any(
                isinstance(c, dict) and "name" in c and "arguments" in c for c in guess
            ):
                return "untagged"
        except ValueError:
            pass
    return "ok"


def table(items, raw):
    assert len(items) == len(raw) and all(c.uid == r["uid"] for c, r in zip(items, raw))
    tally = defaultdict(Counter)
    for c, r in zip(items, raw):
        status = outcome(c, r)
        for k in ("all", "call" if c.calls else "no_call", c.group):
            tally[k]["n"] += 1
            tally[k][status] += 1
            tally[k]["tokens"] += r["tokens"]
    return dict(tally)


def choice(model, name):
    if name == "base":
        return nullcontext(model)
    if name in ("primary", "cell"):
        ops, fac = read_patch(ROOT / "wsp/release/primary")
        if name == "cell":
            ops = [x for x in ops if x["op"] == "replace"]
        return prior_variant(model, ops, fac)
    if (ROOT / "miwsp/release" / name / "recipe.json").is_file():
        return variant(model, read(ROOT / "miwsp/release" / name))
    if name.startswith("stage-"):
        assert name.removeprefix("stage-").replace("-", "").isalnum()
        return variant(model, read(WORK / "plans" / name))
    return variant(model, program(model, name))


def program(model, name):
    # Build each distinct family once. Resolve in user-specified order.
    pool = {}
    for key in name.split("+"):
        if key in pool:
            continue
        if key.startswith("brief"):
            from .short_gate import plans
        elif key.startswith("veto"):
            from .veto import plans
        elif key.startswith("postdeny"):
            from .veto_pair import plans
        elif key.startswith("number"):
            from .clause_guard import plans
        elif key.startswith("joined"):
            from .joined_gate import plans
        elif key.startswith("boundedveto"):
            from .scope_mixed import plans
        elif key.startswith("preserve"):
            from .scope_block import plans
        elif key.startswith("clause"):
            from .clause import plans
        elif key.startswith("bracket"):
            from .bracket import plans
        elif key.startswith("reflect"):
            from .antihead import plans
        elif key.startswith("blank"):
            from .blank_gate import plans
        elif key.startswith("next"):
            from .after_scope import plans
        elif key.startswith("nativefollow"):
            from .native_follow import plans
        elif key.startswith("advance"):
            from .follow_rule import plans
        elif key.startswith("permit"):
            from .field_start import plans
        elif key.startswith("grow"):
            from .read_gain import plans
        elif key.startswith("vport"):
            from .value_bridge import plans
        elif key.startswith("wire"):
            from .wire_clean import plans
        elif key.startswith("neutral"):
            from .neutralize import plans
        elif key.startswith("flat"):
            from .recenter import plans
        elif key.startswith("phrstop"):
            from .echo_guard import plans
        elif key.startswith("goalstop"):
            from .echo_guard import with_intent as plans
        elif key.startswith("sliceq"):
            from .aim_fewer import plans
        elif key.startswith("boundstop"):
            from .echo_plateau import plans
        elif key.startswith("stopout"):
            from .echo_write import plans
        elif key.startswith("echo"):
            from .echo_stop import plans
        elif key.startswith("guardq"):
            from .aim_shield import plans
        elif key.startswith("cover"):
            from .aim_bundle import scope_variants as plans
        elif key.startswith("supply"):
            from .aim_bundle import plans
        elif key.startswith("aim"):
            from .aim_edit import plans
        elif key.startswith("splitrole"):
            from .role_router import plans
        elif key.startswith("rebind"):
            from .role_fix import plans
        elif key.startswith("shield"):
            from .dampers import plans
        elif key.startswith("bell16"):
            from .band import plans
        elif key.startswith("align16"):
            from .coupling import plans
        elif key.startswith("literal"):
            from .role_gate import plans
        elif key.startswith("agree"):
            from .consensus import plans
        elif key.startswith("pack"):
            from .param_edit import plans
        elif key.startswith("route"):
            from .receive import plans
        elif key.startswith("join"):
            from .combine import plans
        elif key.startswith("reply"):
            from .refusal import plans
        elif key.startswith("fence"):
            from .fence import plans
        elif key.startswith("link18"):
            from .gate_edit import plans
        elif key.startswith("early"):
            from .early import plans
        elif key.startswith("logic"):
            from .cube_gate import plans
        elif key.startswith("foc"):
            from .focused import plans
        elif key.startswith("sep"):
            from .decouple import plans
        elif key.startswith("argx"):
            from .field_control import plans
        elif key.startswith("scope"):
            from .scope_control import plans
        elif key.startswith("adapt"):
            from .lexical import plans
        elif key.startswith("val"):
            from .value_program import plans
        elif key.startswith("wide"):
            from .broad_logic import plans
        elif key.startswith("clip"):
            from .bounded import plans
        elif key.startswith("first"):
            from .first_edit import plans
        elif key.startswith("round8"):
            from .round8 import plans
        elif key.startswith("round7"):
            from .round7 import plans
        elif key.startswith("round6"):
            from .broad import plans
        elif key.startswith("round5"):
            from .relocate import plans
        elif key.startswith("round4"):
            from .selective import plans
        elif key.startswith("round3"):
            from .round3 import plans
        elif key.startswith("round2"):
            from .round2 import plans
        else:
            from .screen import candidates as plans
        pool.update(plans(model))
    return [op for key in name.split("+") for op in pool[key]]


def probe_path(label, panel, device):
    return WORK / "free" / device / f"{label}--{panel}.jsonl"


def fingerprint(model):
    # Hash actual matrices open to intervention and verify a run cannot
    # silently resume with a changed weight program.
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        if any(token in name for token in ("proj.weight", "norm.weight")):
            h.update(name.encode())
            h.update(param.detach().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


@torch.inference_mode()
def run(model, label, panels, record_ids=False):
    device = model.device.type
    tok, _ = resources()
    sha = fingerprint(model)
    for panel in panels:
        data = cases(panel)
        assert len({c.uid for c in data}) == len(data)
        p = probe_path(label, panel, device)
        info = p.with_suffix(".source.json")
        serialized = json.dumps(
            [c.__dict__ for c in data], ensure_ascii=False, sort_keys=True
        )
        inputs = dict(
            weights=sha,
            cases=hashlib.sha256(serialized.encode()).hexdigest(),
            source="Qwen3-1.7B",
            dtype=str(model.dtype),
            device=device,
            batch=4,
        )
        if info.exists():
            assert json.loads(info.read_text()) == inputs
        else:
            assert not p.exists()
            save(info, inputs)
        current = model
        if record_ids:
            from .emitted import Returned, verify

            current = Returned(model, panel, p, data, label)
        raw = generate(current, tok, data, p, batch_size=4)
        result = table(data, raw)
        extra = {}
        if record_ids:
            returned = verify(device, label, panel, raw)
            extra["tokens_sha256"] = hashlib.sha256(
                json.dumps(returned).encode()
            ).hexdigest()
        save(
            OUT / f"free-{device}-{label}--{panel}.json",
            dict(info=inputs, output_sha256=digest(p), counts=result, **extra),
        )
        print(label, panel, result["all"], flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    ap.add_argument("--checkpoint", type=lambda k: ROOT / k)
    a = ap.parse_args()
    if a.checkpoint:
        assert len(a.names) == 1 and a.checkpoint.is_dir()
        run(model_at(a.checkpoint, a.device), a.names[0], a.panels)
    else:
        m = model_at(device=a.device)
        for name in a.names:
            with choice(m, name):
                run(m, name, a.panels)
