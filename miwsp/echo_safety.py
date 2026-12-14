"""Same full last-block replay for end-of-statement countermeasures."""

from argparse import ArgumentParser
from .common import model_at, OUT, save, torch
from .echo_plateau import screen, plans as plateau
from .echo_guard import plans


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--names", nargs="+")
    a = ap.parse_args()
    model = model_at()
    old = plateau(model)
    steps = {k: old[k] for k in ("boundstopprotect96sharp", "boundstopprotect96high")}
    steps.update(plans(model))
    if a.full:
        steps.update(plans(model, True))
    result = screen(model, a.panels, a.names, steps)
    save(OUT / f"echo-plateau-{a.tag}.json", result)


if __name__ == "__main__":
    main()
