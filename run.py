import argparse
import os
import tempfile
from pathlib import Path

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import yaml

from adept._run_tracking import TRACKING_BACKENDS, select_tracking


def main():
    parser = argparse.ArgumentParser(description="Automatic Differentiation Enabled Plasma Transport")
    parser.add_argument("--cfg", help="enter path to cfg")
    parser.add_argument("--run_id", help="resume a historical MLflow run")
    parser.add_argument("--tracking", choices=TRACKING_BACKENDS, help="select the run tracking backend")
    parser.add_argument("--dt", help="override grid.dt (for stability/timing runs)")
    parser.add_argument("--tmax", help="override grid.tmax and save.t.tmax (for smoke/timing runs)")
    parser.add_argument("--save-nt", type=int, help="override save.t.nt")
    parser.add_argument("--run-name", help="override run name")
    parser.add_argument("--disable-ib", action="store_true", help="disable inverse-bremsstrahlung heating")
    parser.add_argument(
        "--disable-hidden-density-gradient",
        action="store_true",
        help="disable the kinetic-Ohm hidden density gradient",
    )
    args = parser.parse_args()
    if args.cfg is None and args.run_id is None:
        parser.error("specify --cfg or --run_id")
    run_id = args.run_id or os.environ.get("MLFLOW_RUN_ID")
    if run_id and args.tracking == "ergodic":
        parser.error("Ergodic tracking currently supports fresh, non-restartable ADEPT runs only")

    if args.cfg is None:
        from adept import patched_mlflow as mlflow

        with tempfile.TemporaryDirectory() as destination:
            config_path = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="config.yaml", dst_path=destination
            )
            cfg = yaml.safe_load(Path(config_path).read_text())
    else:
        cfg = yaml.safe_load(Path(f"{args.cfg}.yaml").read_text())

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

    restartable = False
    if cfg.get("solver") == "warpx":
        from adept.warpx.restart import restart_enabled, run_resumable

        restartable = restart_enabled(cfg)

    try:
        tracking = select_tracking(args.tracking, cfg, existing_run=bool(run_id), restartable=restartable)
    except ValueError as exc:
        parser.error(str(exc))

    if restartable:
        # Checkpoint continuations use WarpX's stable MLflow run identity.
        if args.run_id:
            parser.error("resume checkpointed WarpX with --cfg and its existing run directory")
        raise SystemExit(run_resumable(cfg).exit_code)

    from adept import ergoExo

    exo = ergoExo(mlflow_run_id=run_id)
    if tracking == "ergodic":
        exo._run_hosted(cfg)
    else:
        modules = exo.setup(cfg=cfg, record_setup=args.run_id is None)
        exo(modules)


if __name__ == "__main__":
    main()
