"""Integration test only. Never use a preview as a release or measure it on BFCL."""

from tempfile import TemporaryDirectory
from pathlib import Path
from .common import WORK, OUT, BASE, save, model_at
from .free import fingerprint
from .release_program import intervals, scramble
from .staging import compare
from .package import bundle, portable, test
from .weights import variant, export, read, rebuild


def main():
    parts = ["stage-timing", "stage-varied", "stage-adapt", "stage-field"]
    ops = [op for tag in parts for op in read(WORK / "plans" / tag)]
    intervals(ops)
    m = model_at()
    base = fingerprint(m)
    other = scramble(m, ops, 75226)
    intervals(other)
    assert base == fingerprint(m)
    with TemporaryDirectory(dir=WORK) as d:
        tmp = Path(d)
        marks = {}
        for name, trial in [("shuffled", other), ("mi", ops)]:
            sub = tmp / "release" / name
            export(sub, trial, "Integration test only")
            reread = read(sub)
            compare(trial, reread)
            with variant(m, reread):
                marks[name] = fingerprint(m)
            assert fingerprint(m) == base
        assert len({base, *marks.values()}) == 3
        del m
        a = rebuild(BASE, tmp / "checkpoint", tmp / "release/mi")
        save(tmp / "release/mi/manifest.json", a)
        assert fingerprint(model_at(tmp / "checkpoint")) == marks["mi"]
        output = tmp / "deliver.zip"
        info = bundle(output, portable(tmp / "release", True))
        extraction = test(output, a["sha256"], tmp / "checkpoint")
        result = dict(
            purpose="temporary integration check",
            ingredients=parts,
            variants=marks,
            base=base,
            verified=a["verified_tensors"],
            changed=a["changed_entries"],
            package=info,
            extracted=extraction,
        )
        print(result, flush=True)
        save(OUT / "integration-test.json", result)


if __name__ == "__main__":
    main()
