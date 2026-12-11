import argparse
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import yaml

# Parse args early to determine solver type before importing JAX-heavy modules
parser = argparse.ArgumentParser(description="Automatic Differentiation Enabled Plasma Transport")
parser.add_argument("--cfg", help="enter path to cfg")
parser.add_argument("--run_id", help="enter run_id to continue")
parser.add_argument("--dt", help="override grid.dt (for stability/timing runs)")
parser.add_argument("--tmax", help="override grid.tmax and save.t.tmax (for smoke/timing runs)")
parser.add_argument("--save-nt", type=int, help="override save.t.nt")
parser.add_argument("--run-name", help="override mlflow.run")
parser.add_argument("--disable-ib", action="store_true", help="disable inverse-bremsstrahlung heating")
parser.add_argument(
    "--disable-hidden-density-gradient",
    action="store_true",
    help="disable the kinetic-Ohm hidden density gradient",
)
args = parser.parse_args()

# Enable float64 for kinetic solvers (must be done before importing adept)
if args.run_id is None and args.cfg:
    with open(f"{os.path.join(os.getcwd(), args.cfg)}.yaml") as fi:
        cfg = yaml.safe_load(fi)

    if args.dt is not None:
        cfg["grid"]["dt"] = args.dt
    if args.tmax is not None:
        cfg["grid"]["tmax"] = args.tmax
        cfg.setdefault("save", {}).setdefault("t", {})["tmax"] = args.tmax
    if args.save_nt is not None:
        cfg.setdefault("save", {}).setdefault("t", {})["nt"] = args.save_nt
    if args.run_name is not None:
        cfg.setdefault("mlflow", {})["run"] = args.run_name
    if args.disable_ib:
        cfg.get("drivers", {}).pop("ib", None)
    if args.disable_hidden_density_gradient:
        hidden = cfg.get("terms", {}).get("field_solver", {}).get("hidden_density_gradient")
        if hidden is not None:
            hidden["active"] = False

    if cfg.get("solver") not in {"envelope-2d", "lpse-2d"}:
        from jax import config

        config.update("jax_enable_x64", True)

# Now safe to import adept (which imports JAX)
from adept import ergoExo

if __name__ == "__main__":
    if args.run_id is None and cfg.get("solver") == "warpx":
        # Restartable WarpX run: one segment per invocation, same MLflow run
        # throughout; exit 75 means "stopped at a checkpoint, run me again".
        from adept.warpx.restart import restart_enabled, run_resumable

        if restart_enabled(cfg):
            raise SystemExit(run_resumable(cfg).exit_code)

    exo = ergoExo()

    if args.run_id is None:
        # Config already loaded above
        modules = exo.setup(cfg=cfg)
        sol, post_out, run_id = exo(modules)

    else:
        exo.run_job(args.run_id, nested=None)
        run_id = args.run_id
