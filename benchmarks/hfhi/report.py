"""Derived Tracker run with the exact inputs, tables and figures used for RES-245."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

TABLES = ("runs", "modes", "overlaps", "dmd", "branch_overlaps", "parity")
FIGURES = ("controls", "matched", "continuity", "maps")


def summarize_scan(root):
    runs = pd.read_csv(root / "runs.csv").set_index("name")
    matched = runs.query("xi>0 and row>1").vs_reference_pp.abs()
    modes = pd.read_csv(root / "modes.csv").query("seed_y==0").sort_values("f")
    overlap = pd.read_csv(root / "overlaps.csv").set_index(["a", "b"])
    low, high = modes[modes.f == 8].iloc[0], modes[modes.f == 8.5].iloc[0]
    result = {
        "matched_mean_abs_pp": float(matched.mean()),
        "matched_max_abs_pp": float(matched.max()),
        "overlap_f8_f85": float(overlap.loc[("xi1row1", "f85"), "band"]),
        "overlap_seed_f85": float(overlap.loc[("f85", "shift85"), "band"]),
        "max_outward_box_change_pp": float(
            runs.loc[runs.index.str.startswith(("box48x40", "box40x48")), "vs_reference_pp"].abs().max()
        ),
    }
    if low.em_pct < 50 < high.em_pct:
        result["interpolated_f50"] = float(np.interp(50, [low.em_pct, high.em_pct], [low.f, high.f]))
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def publish(root, ids, metrics):
    from adept._run_tracking import _tracker_client

    with TemporaryDirectory() as directory, _tracker_client() as client:
        stage = Path(directory)
        (stage / "inputs.json").write_text(json.dumps(ids, indent=2, sort_keys=True) + "\n")
        names = ["summary.json", *(f"{key}.csv" for key in TABLES), *(f"{key}.png" for key in FIGURES)]
        for name in names:
            (stage / name).write_bytes((root / name).read_bytes())
        experiment = client.experiment("RES-245")
        with client.run(experiment["id"], "HFHI scan analysis") as run:
            print(f"Analysis run {run.id}", flush=True)
            run.append(
                tags={"issue": "RES-245", "pull_request": "https://github.com/ergodicio/adept/pull/402"},
            )
            run.log_directory(stage, direct=True)
            for key, value in metrics.items():
                run.log_metric(key, value, step=0)
