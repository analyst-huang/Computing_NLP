"""Predeclared transfer checks. None are substitute candidates.

Each control already belongs to the independent confirmation design.
Sealing requires verified copies of all control shards. Only the previously
frozen repository scripts can generate or score a result. No per-request
benchmark record is an input to the construction or choice of a control.
"""

from argparse import ArgumentParser
import json
from .common import WORK, BASE, RELEASE, save, digest, torch, model_at
from .free import fingerprint
from .weights import audit, rebuild
from .release_program import configuration
from .bfcl import E, WRK, OUT, LOCK, prepare, invoke, identical

SCOPES = {
    "timing": ["subset"],
    "notiming": ["subset", "single"],
    "eligibility": ["subset"],
    "cts": ["subset"],
    "shuffled": ["subset"],
}
ROOT = WORK / "control-checkpoints"


def shards(manifest):
    assert manifest["verified_tensors"] == 311
    keys = {s: h for s, h in manifest["sha256"].items() if s.endswith(".safetensors")}
    assert len(keys) == 2
    return keys


def checkpoints(create=False):
    cfg = configuration()
    assert cfg["diagnostic_bfcl"] == SCOPES
    ref = json.loads((RELEASE / "compiled.json").read_text())
    plans = {}
    for key, scopes in SCOPES.items():
        assert key in cfg["confirmation"]
        p = ROOT / key
        folder = RELEASE / key
        recorded = folder / "manifest.json"
        if create and not p.exists():
            assert not LOCK.exists()
            meta = rebuild(BASE, p, folder)
        else:
            meta = audit(BASE, p, folder)
        if create:
            assert not LOCK.exists()
            if not recorded.exists():
                save(recorded, meta)
            assert fingerprint(model_at(p)) == ref["variants"][key]["sha256"]
        assert meta == json.loads(recorded.read_text())
        assert digest(folder / "recipe.json") == ref["variants"][key]["recipe"]
        plans[key] = dict(scope=scopes, sha256=shards(meta))
        print(key, scopes, meta["changed_entries"], flush=True)
    assert len(set(tuple(sorted(q["sha256"].values())) for q in plans.values())) == len(
        plans
    )
    return plans


def run(scope, names):
    sealed, cfg = prepare()
    assert cfg["diagnostic_bfcl"] == SCOPES
    main = E / "bfcl-events.jsonl"
    assert main.is_file()
    required = {scope, "score-" + scope}
    assert required <= {
        t["phase"]
        for t in map(json.loads, main.read_text().splitlines())
        if t["returncode"] == 0
    }
    if not names:
        names = [k for k, items in SCOPES.items() if scope in items]
    for name in names:
        spec = sealed["models"][name]
        assert scope in SCOPES[name] == spec["scope"]
        dst = ROOT / name
        assert dst.resolve(strict=True) == dst
        assert shards(audit(BASE, dst, RELEASE / name)) == spec["sha256"]
        event = WRK / f"wsp/work/bench/{name}/events.jsonl"
        for phase in (scope, "score-" + scope):
            prior = (
                [json.loads(row) for row in event.read_text().splitlines()]
                if event.exists()
                else []
            )
            if not any(t["phase"] == phase and t["returncode"] == 0 for t in prior):
                invoke(WRK, "wsp.evaluate", name, phase, "--checkpoint", dst)
        for ref in ("base", "mi"):
            invoke(WRK, "wsp.benchmark", scope, "--base", ref, "--edit", name)
            for suffix in ("json", "csv"):
                path = f"bfcl-{scope}-{ref}-vs-{name}.{suffix}"
                identical(OUT / path, E / path)
        ledger = E / f"bfcl-events-{scope}-{name}.jsonl"
        contents = b"".join(
            line
            for line in event.read_bytes().splitlines(keepends=True)
            if json.loads(line)["phase"] in required
        )
        assert required == {
            t["phase"]
            for t in map(json.loads, contents.splitlines())
            if t["returncode"] == 0
        }
        if not ledger.exists():
            ledger.write_bytes(contents)
        assert ledger.read_bytes() == contents
    from .freeze import verify

    verify()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(4)
    ap = ArgumentParser()
    ap.add_argument("scope", choices=["build", "verify", "single", "subset"])
    ap.add_argument("--names", nargs="+", choices=list(SCOPES))
    a = ap.parse_args()
    if a.scope in ("build", "verify"):
        assert not a.names
        q = checkpoints(a.scope == "build")
        if LOCK.exists():
            sealed = json.loads(LOCK.read_text())
            assert all(v == sealed["models"][k] for k, v in q.items())
    else:
        run(a.scope, a.names)
