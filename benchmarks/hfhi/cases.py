"""Single source of run parameters. Matched rows follow the RES-245 issue order."""

from copy import deepcopy
from pathlib import Path

import yaml

DECK = Path(__file__).resolve().parents[2] / "configs/lpse-2d/hfhi.yaml"
PLASMAS = ((3, 600, 4, 351), (2, 800, 3.5, 400), (4, 500, 4.5, 325), (3, 600, 3, 351), (3, 600, 4, 450))
BOXES = ((32, 40), (40, 40), (48, 40), (40, 48))
CONTROLS = ("reference", "width", "grid", "substeps", "absorber", "seed")
MODES = ("f3", "box40x40f5", "xi07row1", "xi1row1", "f85", "shift85", "box40x40f12")


def matched_f(xi, plasma):
    intensity, length, temp, wave = plasma
    return 8 * xi * (intensity / 3) ** 0.292 * (length / 600) ** 0.490 * (temp / 4) ** (-0.835) * (wave / 351) ** 0.093


def cases():
    base = yaml.safe_load(DECK.read_text())
    configs = {}

    def add(name, f, box=(40, 40), plasma=PLASMAS[0], seed=0):
        cfg = deepcopy(base)
        x, y = box
        intensity, length, temp, wave = plasma
        cfg["mlflow"]["run"] = name
        cfg["grid"].update(xmax=f"{x}um", ymin=f"-{y // 2}um", ymax=f"{y // 2}um")
        cfg["units"].update(
            {
                "laser intensity": f"{intensity}e14W/cm^2",
                "laser_wavelength": f"{wave}nm",
                "reference electron temperature": f"{temp * 1000:g}eV",
            }
        )
        cfg["hfhi"].update(f_number=f, scale_length_um=length, seed_y_um=seed)
        configs[name] = cfg
        return cfg

    for f in (5, 12):
        for kind in CONTROLS:
            cfg = add(f"{kind}-f{f}", f, (32, 32 if kind == "width" else 24), seed=int(kind == "seed"))
            if kind == "grid":
                cfg["grid"]["dx"] = "0.1um"
            elif kind == "substeps":
                cfg["grid"]["light_substeps"] = 4
            elif kind == "absorber":
                cfg["hfhi"]["absorber_rate_per_ps"] = 120
        for x, y in BOXES:
            add(f"box{x}x{y}f{f}", f, (x, y))
    for xi, prefix in ((1, "xi1"), (0.7, "xi07")):
        for i, p in enumerate(PLASMAS, 1):
            add(f"{prefix}row{i}", matched_f(xi, p), plasma=p)
    add("f3", 3)
    add("f85", 8.5)
    add("shift85", 8.5, seed=1)
    return configs


def select(configs, only):
    if not only:
        return configs
    groups = {
        "controls": [k for k in configs if "-" in k],
        "boxes": [k for k in configs if k.startswith("box")],
        "matched": [k for k in configs if k.startswith("xi")],
        "modes": MODES,
    }
    unknown = set(only) - configs.keys() - groups.keys()
    if unknown:
        raise ValueError(f"Unknown cases: {sorted(unknown)}")
    return {k: configs[k] for key in only for k in groups.get(key, [key])}
