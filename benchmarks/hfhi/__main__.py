"""Run the RES-245 scan on CPU or replay its archived Tracker fields."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .cases import cases, select

ARCHIVE = Path(__file__).with_name("published.json")
INPUTS = ("config.yaml", "binary/series.xr", "binary/fields.xr")


def fetch(client, root, name, rid):
    """Stage one complete case. Protect other scans and interrupted downloads."""
    target = root / name
    if target.exists():
        if not (target / "run_id").exists() or (target / "run_id").read_text() != rid:
            raise ValueError(f"Different run already cached for {name}. Choose a new --out.")
        if all((target / key).is_file() for key in INPUTS):
            return
        raise ValueError(f"Incomplete cache for {name}. Choose a new --out.")
    handle = client.attach(rid)
    info = handle.get()
    if info["name"] != name or info["status"] != "finished":
        raise ValueError(f"Expected a finished {name} run, got {rid}")
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / name
        (stage / "binary").mkdir(parents=True)
        for key in INPUTS:
            handle.download_artifact(key, stage / key, revision=info["revision"])
        (stage / "run_id").write_text(rid)
        stage.rename(target)


def run(root, selected):
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax

    jax.config.update("jax_enable_x64", True)
    from adept import ergoExo

    path = root / "runs.json"
    ids = json.loads(path.read_text()) if path.exists() else {}
    for name, cfg in selected.items():
        if name in ids:
            print(f"Reusing {name} {ids[name]}", flush=True)
            continue
        if (root / name).exists():
            raise ValueError(f"Existing cache for {name}. Choose a new --out for fresh solves.")
        ids[name] = ergoExo()._run_hosted(cfg)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ids, indent=2) + "\n")
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "run", "fetch", "analyze", "replay", "all"))
    parser.add_argument("--out", type=Path, default=Path("workdir/hfhi"))
    parser.add_argument("--only", nargs="+", help="Cases or groups: controls, boxes, matched, modes")
    parser.add_argument("--manifest", type=Path, help="Tracker IDs for fetch/replay (defaults to published.json)")
    parser.add_argument(
        "--publish", action="store_true", help="Log derived tables and plots to Tracker after replay or all"
    )
    args = parser.parse_args()
    if args.publish and args.action not in ("replay", "all"):
        parser.error("--publish requires replay or all")
    configs = cases()
    if args.only and args.action not in ("list", "run", "fetch"):
        parser.error("analysis requires all cases")
    if args.manifest and args.action not in ("fetch", "replay"):
        parser.error("--manifest is for fetch or replay")
    selected = select(configs, args.only)
    if args.action == "list":
        print(json.dumps(selected, indent=2))
        return
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.action in ("run", "all"):
        run(root, selected)
    if args.action in ("fetch", "replay", "all"):
        from adept._run_tracking import _tracker_client

        manifest = root / "runs.json" if args.action == "all" else args.manifest or ARCHIVE
        ids = json.loads(manifest.read_text())
        with _tracker_client() as client:
            for name in selected:
                print(name, ids[name], flush=True)
                fetch(client, root, name, ids[name])
    if args.action in ("analyze", "replay", "all"):
        from .analysis import analyze
        from .plots import plot
        from .report import publish, summarize_scan

        analyze(root, configs)
        plot(root)
        metrics = summarize_scan(root)
        print(json.dumps(metrics, indent=2))
        if args.publish:
            publish(root, {k: ids[k] for k in configs}, metrics)


if __name__ == "__main__":
    main()
