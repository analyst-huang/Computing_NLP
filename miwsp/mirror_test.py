"""Test the path layout without any benchmark generation, data or scoring."""

import sys, subprocess, json
from pathlib import Path
from tempfile import TemporaryDirectory
from .bfcl import OLD, layout
from .common import WORK, OUT, save
from .mirror_dialog import install, LIBRARY


def main():
    original = json.loads((OLD / "evidence/LOCK.json").read_text())
    # No phase, execution, scoring, data loader or result inspection.
    code = """
from wsp.evaluate import setup,BASE,hash_file
from wsp.benchmark import MODEL
from wsp import recover, observe_failure, deferred, handoff, covered, window_chain, final_dialog, mixed
import json
folder=setup("layout_check",BASE)
assert not list((folder/"outputs").rglob("*.json"))
assert setup("layout_check",BASE)==folder
print(json.dumps(json.loads((folder/"evidence.json").read_text())["scripts"]))
"""
    with TemporaryDirectory(dir=WORK) as d:
        home = Path(d)
        for i in range(2):
            layout(home, original)
            mirror = install(home)
            assert set(mirror) == set(LIBRARY)
        check = subprocess.run(
            [sys.executable, "-c", code], cwd=home, capture_output=True, text=True
        )
        if check.returncode:
            raise RuntimeError(check.stderr)
        digests = json.loads(check.stdout)
        assert digests == original["scripts"]
    save(
        OUT / "protocol-layout.json",
        dict(
            function="setup only",
            sha256=digests,
            repeat=True,
            inference=False,
            recovery=mirror,
            scoring=False,
        ),
    )
    print("CLI layout verified, setup only", len(digests))


if __name__ == "__main__":
    main()
