"""Independent density scale-length scan, RES-245 section 4."""

import argparse
from copy import deepcopy
from pathlib import Path

from .__main__ import run
from .cases import cases

ENDPOINTS = {300: (5, 6.5, 8), 1200: (8, 10.5, 13)}
INTERIOR = {450: (6.5, 8), 900: (8, 9, 11)}


def density_case(length, f, box=40):
    cfg = deepcopy(cases()["xi1row1"])
    name = f"Ln{length:g}-f{f:g}-box{box}"
    cfg["mlflow"]["run"] = name
    cfg["hfhi"].update(scale_length_um=length, f_number=f)
    cfg["grid"].update(xmax=f"{box}um", ymin=f"-{box / 2:g}um", ymax=f"{box / 2:g}um")
    return name, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("length", type=int, choices=[*ENDPOINTS, 600, *INTERIOR])
    parser.add_argument("--f", nargs="+", type=float, help="Override initial f-numbers for bracket refinement")
    parser.add_argument("--box", type=int, choices=(40, 48), default=40)
    parser.add_argument("--out", type=Path, default=Path("workdir/density"))
    args = parser.parse_args()
    fs = args.f or {**ENDPOINTS, **INTERIOR}.get(args.length)
    if not fs:
        parser.error("Reuse the 600 µm anchor or specify --f for additional controls")
    for f in fs:
        name, cfg = density_case(args.length, f, args.box)
        root = args.out / name
        root.mkdir(parents=True, exist_ok=True)
        print(f"Starting {name}", flush=True)
        run(root, {name: cfg})


if __name__ == "__main__":
    main()
