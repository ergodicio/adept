"""Run one RES-187 illustration from the repository root with python -m experiments.res187.run CASE DIR."""

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import yaml

from adept import ergoExo
from adept._lpse2d_cpp.modules.wide import WideHFHI
from adept._run_tracking import hosted_run, log_metric_history, log_run_metrics

from .outputs import write_outputs

CASES = {"long": (120, 200), "short": (80, 200), "wide": (120, 1000), "plane": (120, 1000), "absorb": (120, 1000)}


def deck(case):
    lx, ly = CASES[case]
    cfg = yaml.safe_load(Path("configs/lpse-2d/hfhi.yaml").read_text())
    cfg["tracking"] = "ergodic"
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


def run_case(case, out, revision):
    cfg = deck(case)
    runner = ergoExo()
    with hosted_run(cfg) as run:
        print("Ergodic Tracker run ID", run.id, flush=True)
        (out / "id").write_text(run.id)
        run.append(tags={"source_revision": revision, "case": case})
        # The standard hosted CLI does not accept a custom module. Keep its
        # tracking context through setup, native execution and verification.
        modules = runner._setup_(cfg, str(out), adept_module=WideHFHI)
        runner.adept_module.output = out
        result = runner._execute_simulation(modules, None)
        t = result["t"]
        if result["steps"] != 32000 or abs(t[-1] - 16) > 1e-10:
            raise ValueError("Incomplete trajectory")
        write_outputs(result, out, case, {"case": case, "run_id": run.id, "revision": revision})
        log_metric_history(
            [
                (i * runner.adept_module.sample, {"rms": float(row[0]), "width_um": float(row[1])})
                for i, row in enumerate(result["stats"])
            ]
        )
        log_run_metrics(runner.adept_module.post_process(result, out)["metrics"])
        run.log_directory(out, direct=True)
        artifacts = run.get()["artifacts"]
        for path in out.rglob("*"):
            if path.is_file():
                name = path.relative_to(out).as_posix()
                if artifacts[name]["size"] != path.stat().st_size:
                    raise ValueError(f"Tracker upload incomplete for {name}")
    receipt = {
        "run": run.id,
        "revision": revision,
        "steps": int(result["steps"]),
        "ps": float(t[-1]),
        "bytes": (out / "binary" / "diagnostics.nc").stat().st_size,
    }
    (out / "done.json").write_text(json.dumps(receipt))


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    case, dest = sys.argv[1:]
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=False)
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError(f"Expected a single visible GPU, got {jax.devices()}")
    revision = (
        os.environ.get("LUDWIG_REVISION") or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    )
    run_case(case, out, revision)
