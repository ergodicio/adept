"""Run one RES-187 illustration from the repository root with python -m experiments.res187.run CASE DIR."""

import json
import os
import sys
from pathlib import Path

import jax
import mlflow
import yaml

from adept import ergoExo
from adept._lpse2d_cpp.modules.wide import WideHFHI

CASES = {"long": (120, 200), "short": (80, 200), "wide": (120, 1000), "plane": (120, 1000), "absorb": (120, 1000)}


def deck(case):
    lx, ly = CASES[case]
    cfg = yaml.safe_load(Path("configs/lpse-2d/hfhi.yaml").read_text())
    cfg["mlflow"].update(experiment="RES-187", run=f"look-{case}")
    cfg["units"]["laser intensity"] = "1e14W/cm^2"
    cfg["grid"].update(xmax=f"{lx}um", ymin=f"-{ly // 2}um", ymax=f"{ly // 2}um", tmax="16ps", smooth_fft_size=False)
    cfg["hfhi"].update(
        central_density_nc=0.255 - lx / 4800,
        absorber_x_um=8,
        fit_start_ps=12,
        real_f=6.7,
        plane=case == "plane",
        phase_seed=187,
        noise_seed=18701,
        noise_rms=1e-12,
    )
    for key in ("f_number", "seed_sigma_um", "seed_x_um", "seed_y_um", "pump_half_length_um", "absorber_y_um"):
        del cfg["hfhi"][key]
    if case == "absorb":
        cfg["hfhi"].update(taper_start_um=400, dark_start_um=450, edge_rate_per_ps=320)
    cfg["save"].update(diagnostic_steps=100, field_steps=200)
    return cfg


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    case, dest = sys.argv[1:]
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=False)
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError(f"Expected a single visible GPU, got {jax.devices()}")
    runner = ergoExo()
    modules = runner.setup(deck(case), adept_module=WideHFHI)
    (out / "id").write_text(runner.mlflow_run_id)
    print("MLflow", runner.mlflow_run_id, flush=True)
    runner.adept_module.output = out
    result, _, rid = runner(modules)
    client = mlflow.MlflowClient()
    from .report import render

    render(result, out / "plots", case)
    client.log_artifacts(rid, str(out / "plots"))
    artifacts = {f.path: f.file_size for f in client.list_artifacts(rid)}
    required = ["config.yaml", "derived_config.yaml", "units.yaml", "array_config.pkl", "fields.npz", "probe.json"]
    required.extend(p.name for p in (out / "plots").glob("*.png"))
    if client.get_run(rid).info.status != "FINISHED" or not all(artifacts.get(k) for k in required):
        raise RuntimeError(f"Check tracking artifacts: {artifacts}")
    receipt = {
        "run": rid,
        "revision": os.environ.get("LUDWIG_REVISION"),
        "steps": int(result["steps"]),
        "ps": float(result["t"][-1]),
        "bytes": artifacts["fields.npz"],
    }
    (out / "done.json").write_text(json.dumps(receipt))
