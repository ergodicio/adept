"""Checkpoint/restart mode of the WarpX wrapper (adept.warpx.restart).

End-to-end tests drive ``run_resumable`` -> ``ergoExo`` -> ``BaseWarpX`` with
``fake_warpx.py`` standing in for the binary and a throwaway SQLite MLflow
store, so they run anywhere. Pass criteria are exact: a run split into
segments must produce the same reduced-table steps and dump iterations as an
uninterrupted run.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from adept.warpx import deck as _deck
from adept.warpx import restart as R

FAKE = Path(__file__).parent / "fake_warpx.py"
FIXTURE_RUN = Path(__file__).parent / "fixtures" / "smoke-1d"  # a real 100-step WarpX 1D run

DECK = """
max_step = 60
geometry.dims = 1
amr.n_cell = 16
geometry.prob_lo = 0.
geometry.prob_hi = 1.e-6
warpx.cfl = 0.99
diagnostics.diags_names = diag1
diag1.diag_type = Full
diag1.format = openpmd
diag1.intervals = 10
warpx.reduced_diags_names = fieldenergy
fieldenergy.type = FieldEnergy
fieldenergy.intervals = 5
"""


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Throwaway MLflow store + fake WarpX binary, cwd in tmp_path."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv(R.POLL_ENV, "0.05")
    monkeypatch.setenv("FAKE_WARPX_STEP_SLEEP", "0.02")
    for k in ("SLURM_JOB_ID", "SLURM_JOB_QOS", "SLURM_RESTART_COUNT", R.STOP_FILE_ENV):
        monkeypatch.delenv(k, raising=False)
    shim = tmp_path / "warpx.1d"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    shim.chmod(0o755)
    deck = tmp_path / "deck"
    deck.write_text(DECK)
    return {"tmp": tmp_path, "shim": shim, "deck": deck}


def manifest(env, run="r1", overrides=None, deck=None, **restart):
    return {
        "solver": "warpx",
        "mlflow": {"experiment": "warpx-restart-test", "run": run},
        "warpx": {
            "deck": str(deck or env["deck"]),
            "binary": str(env["shim"]),
            "mpi_ranks": 1,
            "run_root": str(env["tmp"] / "runs"),
            "overrides": dict(overrides or {}),
            "restart": {"min_start_minutes": 0, **restart},
        },
    }


def run_dir(env, run="r1") -> Path:
    return env["tmp"] / "runs" / "warpx-restart-test" / run


def run_until_complete(cfg, max_segments=30) -> list[R.ResumeResult]:
    out = []
    for _ in range(max_segments):
        res = R.run_resumable(cfg)
        out.append(res)
        if res.status == "complete":
            return out
    raise AssertionError(f"not complete after {max_segments} segments: {out}")


def table_steps(rd: Path) -> list[int]:
    lines = (rd / "diags/reducedfiles/fieldenergy.txt").read_text().splitlines()
    assert lines[0].startswith("#"), "header must stay first"
    assert sum(ln.startswith("#") for ln in lines) == 1, "a restart must not add a second header"
    return [int(ln.split()[0]) for ln in lines[1:]]


def dump_iters(rd: Path) -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in (rd / "diags/diag1").glob("openpmd_*.h5"))


def mlflow_run(run_id):
    from adept import patched_mlflow as mlflow

    return mlflow.tracking.MlflowClient().get_run(run_id)


# ---------------------------------------------------------------------------
# deck preparation


def test_prepare_deck_injects_checkpoint_and_signals():
    prep = R.prepare_deck(_deck.parse_deck(DECK))
    d = prep.deck
    assert prep.injected_chk and prep.chk_prefix == "restart/chk"
    assert d["diagnostics.diags_names"] == ["diag1", "adept_chk"]
    assert d["adept_chk.format"] == "checkpoint" and d["adept_chk.intervals"] == 0
    assert d["adept_chk.dump_last_timestep"] == 1
    assert d["diag1.dump_last_timestep"] == 0
    assert d["warpx.break_signals"] == ["TERM", "USR1"]
    assert d["warpx.checkpoint_signals"] == "USR2"


def test_prepare_deck_reuses_existing_checkpoint_diag():
    base = _deck.parse_deck(
        DECK.replace("diagnostics.diags_names = diag1", "diagnostics.diags_names = diag1 chk")
        + "chk.diag_type = Full\nchk.format = checkpoint\nchk.intervals = 120000\nchk.file_prefix = chkpts/chk\n"
    )
    prep = R.prepare_deck(base)
    assert not prep.injected_chk
    assert prep.chk_diag == "chk" and prep.chk_prefix == "chkpts/chk"
    assert prep.deck["diagnostics.diags_names"] == ["diag1", "chk"]


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ("diag1.dump_last_timestep = 1\n", "off-cadence"),
        ("diag1.openpmd_encoding = g\n", "openpmd_encoding"),
        ("warpx.verbose = 0\n", "verbose"),
        ("max_step = 2*30\n", "literal number"),
        ("diagnostics.diags_names = diag1 btd\nbtd.diag_type = BackTransformed\n", "BackTransformed"),
        (
            "warpx.reduced_diags_names = fieldenergy probe\nprobe.type = FieldProbe\nprobe.integrate = 1\n",
            "integrating FieldProbe",
        ),
        (
            "diagnostics.diags_names = diag1 chk scr\nchk.format = checkpoint\nchk.intervals = 100\n"
            "scr.diag_type = BoundaryScraping\n",
            "scraping buffer",
        ),
        ("warpx.checkpoint_signals = USR1\n", "both"),
        ("warpx.random_seed = 0\n", "must be > 0"),
        (
            "diagnostics.diags_names = diag1 scr\nscr.diag_type = BoundaryScraping\nscr.format = openpmd\n"
            "scr.openpmd_encoding = g\n",
            "scr.openpmd_encoding = g",
        ),
    ],
)
def test_prepare_deck_rejects(extra, match):
    with pytest.raises(ValueError, match=match):
        R.prepare_deck(_deck.parse_deck(DECK + extra))


def test_compare_base_decks():
    old = _deck.parse_deck(DECK)
    assert R.compare_base_decks(old, dict(old)) is False
    assert R.compare_base_decks(old, {**old, "max_step": 80}) is True
    with pytest.raises(ValueError, match="only increases"):
        R.compare_base_decks(old, {**old, "max_step": 40})
    with pytest.raises(ValueError, match=r"amr\.n_cell"):
        R.compare_base_decks(old, {**old, "amr.n_cell": 32})
    with pytest.raises(ValueError, match="added or removed"):
        R.compare_base_decks(old, {**old, "stop_time": 1e-12})


# ---------------------------------------------------------------------------
# rewind and checkpoint trust


def test_truncate_table_drops_later_and_partial_rows(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("#[0]step() [1]time(s)\n5 1.0\n10 2.0\n15 3.0\n20 4.0\n25 5.")  # last row partial
    removed_to = tmp_path / "removed"
    assert R.truncate_table(p, 10, removed_to) == 3
    assert p.read_text() == "#[0]step() [1]time(s)\n5 1.0\n10 2.0\n"
    assert removed_to.read_text().count("\n") == 3


def test_truncate_table_fieldprobe_header_kept(tmp_path):
    p = tmp_path / "probe.txt"
    p.write_text("[0]step() [1]time(s) [2]x(m)\n10 1.0 0.1\n10 1.0 0.2\n20 2.0 0.1\n20 2.0 0.2\n")
    R.truncate_table(p, 10)
    assert p.read_text() == "[0]step() [1]time(s) [2]x(m)\n10 1.0 0.1\n10 1.0 0.2\n"


def test_rewind_outputs_moves_later_dumps(tmp_path):
    deck = R.prepare_deck(_deck.parse_deck(DECK)).deck
    (tmp_path / "diags/diag1").mkdir(parents=True)
    for it in (0, 10, 20, 30):
        (tmp_path / f"diags/diag1/openpmd_{it:06d}.h5").write_bytes(b"x")
    (tmp_path / "diags/reducedfiles").mkdir(parents=True)
    (tmp_path / "diags/reducedfiles/fieldenergy.txt").write_text("#h\n" + "".join(f"{s} 0\n" for s in range(5, 35, 5)))
    rew = R.rewind_outputs(tmp_path, deck, 20, tmp_path / "rewound/segment-002")
    assert rew == {"moved": 1, "rows_removed": 2}
    assert dump_iters(tmp_path) == [0, 10, 20]
    assert (tmp_path / "rewound/segment-002/diags/diag1/openpmd_000030.h5").is_file()
    assert table_steps(tmp_path) == [5, 10, 15, 20]


def _fake_chk(root: Path, step: int, *, dm: bool = True) -> Path:
    d = root / f"restart/chk{step:09d}"
    (d / "Level_0").mkdir(parents=True)
    (d / "WarpXHeader").write_text(f"Checkpoint version: 1\n1\n{step} \n1 \n{step * 1e-16} \n0 \n1e-16 \n")
    if dm:
        (d / "Level_0/DM").write_text("1\n")
    return d


def test_checkpoint_trust_rules(tmp_path):
    def classify(**kw):
        good, bad = R.classify_checkpoints(tmp_path, "restart/chk", **{"trusted": set(), **kw})
        return [c.step for c in good], [c.step for c in bad]

    _fake_chk(tmp_path, 10)
    _fake_chk(tmp_path, 20)
    # newest has a complete payload but no evidence WarpX finished it
    assert classify(exited_cleanly=False, step_printed=20) == ([10], [20])
    assert classify(exited_cleanly=False, step_printed=21) == ([10, 20], [])  # a later STEP line
    assert classify(exited_cleanly=True, step_printed=-1) == ([10, 20], [])  # clean exit
    assert classify(exited_cleanly=False, step_printed=-1, trusted={20}) == ([10, 20], [])  # validated before
    _fake_chk(tmp_path, 30, dm=False)  # killed mid-write
    # starting checkpoint 30 proves 20 was finished; 30 itself is never trusted
    assert classify(exited_cleanly=False, step_printed=20) == ([10, 20], [30])
    assert classify(exited_cleanly=True, step_printed=99) == ([10, 20], [30])
    good, _ = R.classify_checkpoints(tmp_path, "restart/chk", exited_cleanly=True, step_printed=-1, trusted=set())
    removed = R.prune_checkpoints(tmp_path, "restart/chk", good)
    assert removed == [str(tmp_path / "restart/chk000000010")]
    assert (tmp_path / "restart/chk000000020").is_dir()


# ---------------------------------------------------------------------------
# end to end through ergoExo


def test_segmented_run_matches_uninterrupted(env):
    ref = run_until_complete(manifest(env, run="ref"))
    assert len(ref) == 1
    results = run_until_complete(manifest(env, run="seg", stop_after=0.01))  # ~0.6 s per segment
    assert len(results) >= 2, "stop_after should split the run"
    assert all(r.exit_code == R.EXIT_CHECKPOINTED for r in results[:-1]) and results[-1].exit_code == 0
    assert len({r.mlflow_run_id for r in results}) == 1, "one MLflow run per simulation"

    ref_dir, seg_dir = run_dir(env, "ref"), run_dir(env, "seg")
    assert table_steps(seg_dir) == table_steps(ref_dir) == list(range(5, 65, 5))
    assert dump_iters(seg_dir) == dump_iters(ref_dir) == [10, 20, 30, 40, 50, 60]

    state = R.load_state(seg_dir)
    assert state["status"] == "complete" and len(state["segments"]) == len(results)
    for seg in state["segments"]:
        assert (seg_dir / f"segments/{seg['index']:03d}/job.json").is_file()
    assert [c.step for c in R.list_checkpoints(seg_dir, "restart/chk")] == [60], "only the final checkpoint is kept"

    run = mlflow_run(results[-1].mlflow_run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["warpx.restart.state"] == "complete"
    assert run.data.params["deck.max_step_1"] == "60" and "deck.max_step" not in run.data.params
    assert "warpx.binary" not in run.data.params, "operational keys stay out of params in restart mode"
    assert run.data.metrics["final_step"] == 60
    assert run.data.metrics["restart_segments"] == len(results)
    from adept import patched_mlflow as mlflow

    arts = {a.path for a in mlflow.tracking.MlflowClient().list_artifacts(run.info.run_id, "segments")}
    assert arts == {f"segments/{k:03d}" for k in range(1, len(results) + 1)}


def test_checkpointed_run_is_killed_in_mlflow(env):
    res = R.run_resumable(manifest(env, stop_after=0.006))
    assert res.status == "checkpointed" and res.exit_code == R.EXIT_CHECKPOINTED
    run = mlflow_run(res.mlflow_run_id)
    assert run.info.status == "KILLED" and run.data.tags["warpx.restart.state"] == "checkpointed"
    seg = R.load_state(run_dir(env))["segments"][0]
    assert seg["reason"] == "walltime" and seg["exit_code"] == 0
    assert ["SIGUSR1", "walltime"] in seg["signals_sent"]


def test_stop_file(env, monkeypatch):
    stop = env["tmp"] / "stop"
    monkeypatch.setenv(R.STOP_FILE_ENV, str(stop))
    log = run_dir(env) / "stdout.log"

    def touch_when_stepping():  # the "sentinel": fires once WarpX is running
        for _ in range(600):
            if log.is_file() and "STEP 5 ends" in log.read_text(errors="replace"):
                stop.touch()
                return
            time.sleep(0.02)

    threading.Thread(target=touch_when_stepping, daemon=True).start()
    res = R.run_resumable(manifest(env))
    assert res.status == "checkpointed"
    assert R.load_state(run_dir(env))["segments"][0]["reason"] == "stop_file"
    # A stop requested before the segment starts launches nothing and records no segment.
    res = R.run_resumable(manifest(env))
    assert res.status == "checkpointed" and "before start" in res.detail
    assert len(R.load_state(run_dir(env))["segments"]) == 1
    stop.unlink()
    assert run_until_complete(manifest(env))[-1].status == "complete"
    assert table_steps(run_dir(env)) == list(range(5, 65, 5))


def test_signals_wait_for_warpx_handlers(env, monkeypatch):
    """A stop due before WarpX installs its handlers must not kill it."""
    monkeypatch.setenv("FAKE_WARPX_STARTUP", "1.0")
    res = R.run_resumable(manifest(env, stop_after=0.001))
    assert res.status == "checkpointed"
    seg = R.load_state(run_dir(env))["segments"][0]
    assert seg["exit_code"] == 0, "USR1 before the handlers would have killed WarpX (exit -10)"


def test_kill_during_checkpoint_write_falls_back(env, monkeypatch):
    deck = env["tmp"] / "deck-chk"
    deck.write_text(
        DECK.replace("diagnostics.diags_names = diag1", "diagnostics.diags_names = diag1 chk")
        + "chk.diag_type = Full\nchk.format = checkpoint\nchk.intervals = 20\nchk.file_prefix = chkpts/chk\n"
    )
    monkeypatch.setenv("FAKE_WARPX_PARTIAL_CHK_AT", "35")
    res = R.run_resumable(manifest(env, deck=deck))
    assert res.status == "checkpointed"  # killed (-9) after a complete checkpoint at 20
    rd = run_dir(env)
    seg = R.load_state(rd)["segments"][0]
    assert seg["exit_code"] == -9 and seg["end_step"] == 20
    monkeypatch.delenv("FAKE_WARPX_PARTIAL_CHK_AT")
    assert run_until_complete(manifest(env, deck=deck))[-1].status == "complete"
    seg2 = R.load_state(rd)["segments"][1]
    assert seg2["restart_step"] == 20
    assert (rd / "chkpts/chk000035.incomplete").is_dir(), "the partial checkpoint is kept aside, never used"
    assert table_steps(rd) == list(range(5, 65, 5))
    assert dump_iters(rd) == [10, 20, 30, 40, 50, 60]
    assert (rd / "rewound/segment-002/diags/diag1/openpmd_000030.h5").is_file()


def test_crash_without_progress_raises_then_resumes(env, monkeypatch):
    monkeypatch.setenv("FAKE_WARPX_CRASH_AT", "3")
    with pytest.raises(RuntimeError, match="no new complete checkpoint"):
        R.run_resumable(manifest(env))
    state = R.load_state(run_dir(env))
    assert state["status"] == "failed"
    assert mlflow_run(state["mlflow_run_id"]).info.status == "FAILED"
    monkeypatch.delenv("FAKE_WARPX_CRASH_AT")
    results = run_until_complete(manifest(env))
    assert results[-1].mlflow_run_id == state["mlflow_run_id"]


def test_complete_run_refuses_rerun_and_extends(env):
    first = run_until_complete(manifest(env))[-1]
    with pytest.raises(RuntimeError, match="already complete"):
        R.run_resumable(manifest(env))
    ext = run_until_complete(manifest(env, overrides={"max_step": 80}))[-1]
    assert ext.mlflow_run_id == first.mlflow_run_id
    rd = run_dir(env)
    assert table_steps(rd) == list(range(5, 85, 5))
    state = R.load_state(rd)
    assert state["legs"] == [{"max_step": 60, "stop_time": None}, {"max_step": 80, "stop_time": None}]
    assert state["segments"][-1]["restart_step"] == 60
    params = mlflow_run(ext.mlflow_run_id).data.params
    assert params["deck.max_step_1"] == "60" and params["deck.max_step_2"] == "80"
    with pytest.raises(ValueError, match="only increases"):
        R.run_resumable(manifest(env, overrides={"max_step": 70}))


def test_wrong_mlflow_run_is_refused(env):
    from adept import ergoExo

    R.run_resumable(manifest(env, stop_after=0.006))
    exo = ergoExo()  # a driver that does not resume the stored run
    modules = exo.setup(cfg=manifest(env, stop_after=0.006))
    with pytest.raises(RuntimeError, match="belongs to MLflow run"):
        exo(modules)


def test_live_lock_holder_is_refused(env):
    rd = run_dir(env)
    rd.mkdir(parents=True)
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (rd / R.LOCK_DIR).mkdir()
        (rd / R.LOCK_DIR / "1").write_text(
            json.dumps({"job_id": None, "host": socket.gethostname(), "pid": holder.pid, "restart_count": 0})
        )
        with pytest.raises(RuntimeError, match="is locked by"):
            R.run_resumable(manifest(env))
    finally:
        holder.kill()
        holder.wait()
    # dead holder on this host: stale, replaced
    assert run_until_complete(manifest(env))[-1].status == "complete"


def test_scheduled_checkpoints_are_rotated(env, monkeypatch):
    monkeypatch.setenv("FAKE_WARPX_STEP_SLEEP", "0.03")
    res = run_until_complete(manifest(env, checkpoint_every=0.005))  # every 0.3 s over a ~1.8 s run
    rd = run_dir(env)
    seg = R.load_state(rd)["segments"][0]
    assert len(res) == 1 and sum(s == ["SIGUSR2", "schedule"] for s in seg["signals_sent"]) >= 3
    assert [c.step for c in R.list_checkpoints(rd, "restart/chk")] == [60]
    assert dump_iters(rd) == [10, 20, 30, 40, 50, 60], "checkpoint signals add no field dumps"


def test_restart_block_absent_keeps_old_behaviour(env):
    from adept import ergoExo

    cfg = manifest(env)
    del cfg["warpx"]["restart"]
    exo = ergoExo()
    modules = exo.setup(cfg=cfg)
    out, _post, _rid = exo(modules)
    rd = Path(out["solver result"]["run_dir"])
    assert rd.parent == env["tmp"] / "runs" and not (rd / R.STATE_FILE).exists()
    assert table_steps(rd) == list(range(5, 65, 5))


def _artifact_tree(run_id: str, path: str, dst: Path) -> Path:
    from adept import patched_mlflow as mlflow

    return Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=path, dst_path=str(dst)))


def _datasets(root: Path) -> dict:
    import xarray as xr

    out = {}
    for p in sorted(root.rglob("*.nc")):
        with xr.open_dataset(p) as ds:
            out[str(p.relative_to(root))] = ds.load()
    return out


# Periodic checkpoints for the kill case: the fake writes checkpoints at 30 and 60, is killed while writing the
# one at 75 (after the real rows up to step 70 are on disk), and the next segment must restart from 60.
_KILL_CASE_OVERRIDES = {
    "diagnostics.diags_names": ["diag1", "chk"],
    "chk.diag_type": "Full",
    "chk.format": "checkpoint",
    "chk.intervals": 30,
    "chk.file_prefix": "chkpts/chk",
}


@pytest.mark.parametrize("case", ["clean_stops", "kill_during_checkpoint"])
def test_resumed_run_postprocessing_matches_uninterrupted(env, monkeypatch, case):
    """Post-processing of a run split into segments equals that of the same run in one segment, on real
    WarpX output: the fake binary replays the smoke-1d fixture (openPMD field + particle dumps at steps
    0/50/100, FieldEnergy/ParticleEnergy rows every 10 steps), so the restart path feeds the real NetCDF
    conversion, energy history, metrics and plots. ``clean_stops`` splits the run with checkpoint-and-stop
    signals; ``kill_during_checkpoint`` kills it mid-checkpoint so the next segment restarts from an older
    checkpoint and must rewind the real tables. Exact comparison of every binary/ dataset."""
    import xarray as xr

    monkeypatch.setenv("FAKE_WARPX_REPLAY", str(FIXTURE_RUN))
    deck = env["tmp"] / "deck-smoke-1d"
    shutil.copy(FIXTURE_RUN / "inputs", deck)
    ref = run_until_complete(manifest(env, run="replay-ref", deck=deck))
    if case == "clean_stops":
        seg = run_until_complete(manifest(env, run="replay-seg", deck=deck, stop_after=0.01))
        assert len(seg) >= 2, "stop_after should split the replayed run"
    else:
        cfg = manifest(env, run="replay-seg", deck=deck, overrides=_KILL_CASE_OVERRIDES)
        monkeypatch.setenv("FAKE_WARPX_PARTIAL_CHK_AT", "75")
        first = R.run_resumable(cfg)
        assert first.status == "checkpointed"
        monkeypatch.delenv("FAKE_WARPX_PARTIAL_CHK_AT")
        seg = [first, *run_until_complete(cfg)]
        segs = R.load_state(run_dir(env, "replay-seg"))["segments"]
        assert segs[0]["exit_code"] == -9 and segs[1]["restart_step"] == 60
        assert segs[1]["rewound"]["rows_removed"] >= 2, "the real step-70 rows must be rewound"
    assert len(ref) == 1

    a = _datasets(_artifact_tree(ref[-1].mlflow_run_id, "binary", env["tmp"] / "dl-ref"))
    b = _datasets(_artifact_tree(seg[-1].mlflow_run_id, "binary", env["tmp"] / "dl-seg"))
    assert {"FLD/e1.nc", "HIST/energy.nc", "RAW/electrons.nc"} <= set(a), sorted(a)
    assert sorted(b) == sorted(a)
    for key in a:
        xr.testing.assert_equal(b[key], a[key])  # values and coordinates; attrs carry run paths
    # the three dumps of the real run, nothing duplicated or lost by the restarts
    fld_time = [d for d, n in a["FLD/e1.nc"].sizes.items() if n == 3]
    assert fld_time, f"expected a 3-sample time axis in FLD/e1.nc, got {dict(a['FLD/e1.nc'].sizes)}"

    plots_a = _artifact_tree(ref[-1].mlflow_run_id, "plots", env["tmp"] / "dl-ref")
    plots_b = _artifact_tree(seg[-1].mlflow_run_id, "plots", env["tmp"] / "dl-seg")
    pngs_a = sorted(str(p.relative_to(plots_a)) for p in plots_a.rglob("*.png"))
    pngs_b = sorted(str(p.relative_to(plots_b)) for p in plots_b.rglob("*.png"))
    assert "spacetime/e1.png" in pngs_a
    assert pngs_b == pngs_a

    ma, mb = mlflow_run(ref[-1].mlflow_run_id).data.metrics, mlflow_run(seg[-1].mlflow_run_id).data.metrics
    for k in ("field_energy_final", "efield_energy_final", "bfield_energy_final", "energy_drift_frac"):
        assert mb[k] == ma[k], k
    assert ma["final_step"] == mb["final_step"] == 100
    assert mb["restart_segments"] == len(seg)


@pytest.mark.parametrize(
    ("deck_seed", "k", "expected"),
    [
        (None, 1, 1),  # absent = "default" = 1 in WarpX
        ("default", 2, 1 + R.SEED_STRIDE),
        (7, 3, 7 + 2 * R.SEED_STRIDE),
        ("7", 2, 7 + R.SEED_STRIDE),
        ("random", 5, None),  # WarpX already draws a new seed at every start
    ],
)
def test_segment_seed(deck_seed, k, expected):
    assert R.segment_seed(deck_seed, k) == expected


@pytest.mark.parametrize("bad", [0, -3, "abc"])
def test_segment_seed_rejects_invalid(bad):
    with pytest.raises(ValueError, match="random_seed"):
        R.segment_seed(bad, 2)


def test_segment_seed_overflow_raises():
    with pytest.raises(ValueError, match="exceeds"):
        R.segment_seed(R.SEED_MAX - 10, 2)


def test_restarted_segments_get_their_own_seed(env):
    """Segment 1 keeps the deck's seed (identical to an uninterrupted run); every segment that restarts from a
    checkpoint passes base + SEED_STRIDE * (k - 1) to WarpX on the command line."""
    results = run_until_complete(manifest(env, overrides={"warpx.random_seed": 5}, stop_after=0.01))
    assert len(results) >= 2
    rd = run_dir(env)
    segs = R.load_state(rd)["segments"]
    assert segs[0]["restart_step"] is None and segs[0]["random_seed"] is None
    for seg in segs[1:]:
        k = seg["index"]
        assert seg["restart_step"] is not None
        assert seg["random_seed"] == 5 + R.SEED_STRIDE * (k - 1)
        used = _deck.parse_deck_file(rd / f"segments/{k:03d}/warpx_used_inputs")
        assert str(used["warpx.random_seed"]) == str(seg["random_seed"]), "WarpX must receive the segment seed"
    first_used = _deck.parse_deck_file(rd / "segments/001/warpx_used_inputs")
    assert first_used["warpx.random_seed"] == 5


# ---------------------------------------------------------------------------
# code-review findings on #398 (each test fails on the code before the fix)


def test_one_element_list_override_resumes(env):
    """[1] A one-element list override reads back as a scalar from inputs.base; resuming must not see that as
    a changed deck."""
    results = run_until_complete(manifest(env, overrides={"diagnostics.diags_names": ["diag1"]}, stop_after=0.01))
    assert len(results) >= 2 and results[-1].status == "complete"


def test_missing_checkpoints_never_restart_from_zero(env):
    """[2] Earlier progress but no checkpoint left (deleted / purged): refuse, move nothing."""
    first = R.run_resumable(manifest(env, stop_after=0.01))
    assert first.status == "checkpointed"
    rd = run_dir(env)
    rows_before = table_steps(rd)
    shutil.rmtree(rd / "restart")
    with pytest.raises(RuntimeError, match="no usable checkpoint"):
        R.run_resumable(manifest(env, stop_after=0.01))
    assert table_steps(rd) == rows_before
    assert not (rd / R.REWOUND_DIR).exists()


def test_rewind_plotfiles_belong_to_the_longest_prefix(tmp_path):
    """[3] diag12's step-5 plotfile is not diag1's step 2000005, and a checkpoint whose name extends a
    plotfile prefix is never moved."""
    deck = _deck.parse_deck(
        "diagnostics.diags_names = d1 d12 pf ck\n"
        "d1.format = plotfile\nd1.file_prefix = diags/diag1\n"
        "d12.format = plotfile\nd12.file_prefix = diags/diag12\n"
        "pf.format = plotfile\npf.file_prefix = diags/plt\n"
        "ck.format = checkpoint\nck.file_prefix = diags/plt2\n"
    )
    names = ["diag1000010", "diag1000060", "diag12000005", "diag12000060", "plt000010", "plt000060", "plt2000100"]
    for n in names:
        (tmp_path / "diags" / n).mkdir(parents=True)
    R.rewind_outputs(tmp_path, deck, 50, tmp_path / "rewound/segment-002")
    left = sorted(p.name for p in (tmp_path / "diags").iterdir())
    assert left == ["diag1000010", "diag12000005", "plt000010", "plt2000100"]
    assert sorted(p.name for p in (tmp_path / "rewound/segment-002/diags").iterdir()) == [
        "diag1000060",
        "diag12000060",
        "plt000060",
    ]


@pytest.mark.parametrize(
    ("rc", "stdout", "stderr", "expected"),
    [
        (0, "RUNNING", "", True),
        (0, "", "", False),
        (1, "", "slurm_load_jobs error: Invalid job id specified", False),
        (1, "", "slurm_load_jobs error: Socket timed out on send/recv operation", None),
    ],
)
def test_slurm_job_active_failure_is_unknown(tmp_path, monkeypatch, rc, stdout, stderr, expected):
    """[4] A failing squeue is 'unknown', never 'inactive' (which would steal a live lock)."""
    fake = tmp_path / "squeue"
    fake.write_text(f"#!/bin/sh\necho '{stdout}'\necho '{stderr}' >&2\nexit {rc}\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(R, "SQUEUE_RETRY_DELAYS", (0.0, 0.0))
    assert R._slurm_job_active("12345") is expected


@pytest.mark.parametrize("released_between", [False, True])
def test_stale_takeover_never_lets_two_holders_in(tmp_path, released_between):
    """[5] The reviewer's interleaving: B judges the dead holder stale; before B creates its own lock, A takes
    the lock over and C tries too (and, in the second case, A releases and D takes it). Exactly one holder at
    every moment; B and C are refused; A's / D's lock file is never touched."""
    d = tmp_path / "lock"
    d.mkdir()
    (d / "1").write_text(json.dumps({"pid": "dead"}))

    def is_stale(h):
        return h.get("pid") == "dead"

    out = {}

    def b_is_stale(h):
        if h.get("pid") == "dead" and "A" not in out:  # B has decided; the others act before B creates "2"
            out["A"] = R.numbered_lock_acquire(d, {"pid": "A"}, is_stale)
            out["C"] = R.numbered_lock_acquire(d, {"pid": "C"}, is_stale)
            if released_between:
                R.numbered_lock_release(d, 2)
                out["D"] = R.numbered_lock_acquire(d, {"pid": "D"}, is_stale)
        return is_stale(h)

    out["B"] = R.numbered_lock_acquire(d, {"pid": "B"}, b_is_stale)
    winner, n = ("D", 3) if released_between else ("A", 2)
    assert out["A"] == (2, None)
    assert out["C"] == (None, {"pid": "A"})
    if released_between:
        assert out["D"] == (3, None)
    assert out["B"] == (None, {"pid": winner}), "B must see the new holder, not take the lock"
    assert R.lock_holder(d) == (n, {"pid": winner})
    assert json.loads((d / "2").read_text()) == {"pid": "A"}


_RACE_SCRIPT = """
import json, sys, time
from pathlib import Path
from adept.warpx import restart as R

root, i, rounds = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
(root / f"ready.{i}").touch()
while not (root / "go").exists():
    time.sleep(0.005)
t0 = float((root / "go").read_text())
me = R._job_identity()
out = []
for r in range(rounds):
    while time.time() < t0 + 0.5 * r:
        pass
    n, holder = R.numbered_lock_acquire(root / f"round{r}", me, lambda h: R._lock_is_stale(h, me))
    out.append(n)
print(json.dumps(out), flush=True)
while not (root / "done").exists():  # winners stay alive until every round is judged
    time.sleep(0.01)
"""


def test_numbered_lock_multiprocess_race(tmp_path, monkeypatch):
    """[5] 8 processes race for one stale lock in each of 5 rounds (released at the same instant).
    Criterion fixed before running: in every round exactly one process acquires, as number 2."""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    nproc, rounds = 8, 5
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    for r in range(rounds):
        (tmp_path / f"round{r}").mkdir()
        (tmp_path / f"round{r}" / "1").write_text(
            json.dumps({"job_id": None, "host": socket.gethostname(), "pid": dead.pid, "restart_count": 0})
        )
    script = tmp_path / "race.py"
    script.write_text(_RACE_SCRIPT)
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), str(tmp_path), str(i), str(rounds)], stdout=subprocess.PIPE, text=True
        )
        for i in range(nproc)
    ]
    try:
        deadline = time.time() + 120
        while len(list(tmp_path.glob("ready.*"))) < nproc:
            assert time.time() < deadline, "race processes did not start"
            assert all(p.poll() is None for p in procs), "a race process exited early"
            time.sleep(0.05)
        (tmp_path / "go").write_text(str(time.time() + 0.5))
        results = [json.loads(p.stdout.readline()) for p in procs]
    finally:
        (tmp_path / "done").touch()
        for p in procs:
            p.wait(timeout=60)
    for r in range(rounds):
        got = [res[r] for res in results]
        assert got.count(2) == 1 and got.count(None) == nproc - 1, f"round {r}: {got}"


def test_crash_by_signal_is_a_failure_not_a_stop(env, monkeypatch):
    """[6] SIGSEGV after a checkpoint is a crash: RuntimeError, not a checkpointed segment to requeue."""
    deck = env["tmp"] / "deck-chk"
    deck.write_text(
        DECK.replace("diagnostics.diags_names = diag1", "diagnostics.diags_names = diag1 chk")
        + "chk.diag_type = Full\nchk.format = checkpoint\nchk.intervals = 20\nchk.file_prefix = chkpts/chk\n"
    )
    monkeypatch.setenv("FAKE_WARPX_SIGNAL_AT", "35:SEGV")
    with pytest.raises(RuntimeError, match="crash without a stop request"):
        R.run_resumable(manifest(env, deck=deck))
    seg = R.load_state(run_dir(env))["segments"][0]
    assert seg["exit_code"] == -11 and seg["reason"] == "failed"
    monkeypatch.delenv("FAKE_WARPX_SIGNAL_AT")
    assert run_until_complete(manifest(env, deck=deck))[-1].status == "complete"  # still resumable from 20


def test_stop_file_from_before_the_job_is_ignored(env, monkeypatch):
    """[7] A stop file older than the job/segment start (fixed path, earlier job) does not stop it."""
    stop = env["tmp"] / "STOP"
    stop.touch()
    old = time.time() - 3600
    os.utime(stop, (old, old))
    monkeypatch.setenv(R.STOP_FILE_ENV, str(stop))
    results = run_until_complete(manifest(env))
    assert len(results) == 1 and results[0].status == "complete"


def test_rerunning_a_complete_run_leaves_it_finished(env):
    """[8] 'already complete' and a changed deck are refused before the MLflow run is reopened."""
    done = run_until_complete(manifest(env))[-1]
    with pytest.raises(RuntimeError, match="already complete"):
        R.run_resumable(manifest(env))
    with pytest.raises(ValueError, match="deck differs"):
        R.run_resumable(manifest(env, overrides={"amr.n_cell": 32}))
    run = mlflow_run(done.mlflow_run_id)
    assert run.info.status == "FINISHED" and run.data.tags["warpx.restart.state"] == "complete"


@pytest.mark.parametrize(
    ("restart", "expected"),
    [({}, True), (True, True), ({"stop_after": 5}, True), (None, False), (False, False), ({"enabled": False}, False)],
)
def test_restart_enabled_matches_restart_config(restart, expected):
    """[9] run.py's switch is the same test RestartConfig uses (an empty block turns restart mode on)."""
    cfg = {"solver": "warpx", "warpx": {"deck": "x", "restart": restart}}
    assert R.restart_enabled(cfg) is expected


def test_quarantine_incomplete_twice(tmp_path):
    """[10] A second half-written checkpoint of the same step gets its own .incomplete name."""
    for _ in range(2):
        d = tmp_path / "restart/chk000002000"
        (d / "Level_0").mkdir(parents=True)
        (d / "WarpXHeader").write_text("x")
        R.quarantine_incomplete(d)
    quarantined = sorted(p.name for p in (tmp_path / "restart").iterdir())
    assert len(quarantined) == 2 and all(n.startswith("chk000002000.incomplete") for n in quarantined)


@pytest.mark.parametrize(
    "extra",
    [
        "diag1.file_prefix = /pscratch/elsewhere/diag1\n",
        "diag1.file_prefix = ../shared/diag1\n",
        "reduced_diags.path = /pscratch/elsewhere/reduced/\n",
        "fieldenergy.path = ../reduced/\n",
        "diagnostics.diags_names = diag1 chk\nchk.format = checkpoint\nchk.file_prefix = /abs/chk/chk\n",
    ],
)
def test_prepare_deck_rejects_outputs_outside_the_run_dir(extra):
    """[11] Rewind and rotation work inside the run directory; absolute or escaping paths are refused."""
    with pytest.raises(ValueError, match="inside the run directory"):
        R.prepare_deck(_deck.parse_deck(DECK + extra))


def test_lock_released_when_ergoexo_fails_after_the_solve(env, monkeypatch):
    """[12] A failure between the WarpX run and post-processing must not leave the run directory locked."""
    from adept.warpx.base import BaseWarpX

    def boom(self, run_output, td):
        raise RuntimeError("post-processing never started")

    monkeypatch.setattr(BaseWarpX, "post_process", boom)
    with pytest.raises(RuntimeError, match="never started"):
        R.run_resumable(manifest(env))
    assert R.lock_holder(run_dir(env) / R.LOCK_DIR) is None


# ---------------------------------------------------------------------------
# follow-up sweep after verifying #398's review fixes


def _fake_squeue(tmp_path, monkeypatch, *, rc, stdout="", stderr=""):
    """An squeue on PATH that answers once per call and counts its calls in ``squeue.calls``."""
    calls = tmp_path / "squeue.calls"
    fake = tmp_path / "squeue"
    fake.write_text(f"#!/bin/sh\necho x >> '{calls}'\necho '{stdout}'\necho '{stderr}' >&2\nexit {rc}\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(R, "SQUEUE_RETRY_DELAYS", (0.0, 0.0))
    return calls


@pytest.mark.parametrize(
    ("rc", "stdout", "env", "expected", "n_calls"),
    [
        (0, "2026-12-10T10:00:00|2026-12-10T14:00:00", {}, "squeue", 1),
        (1, "", {"SLURM_JOB_START_TIME": "1765000000", "SLURM_JOB_END_TIME": "1765014400"}, "env", 3),
        (1, "", {}, "none", 3),
    ],
)
def test_slurm_job_times_retries_then_falls_back_to_env(tmp_path, monkeypatch, rc, stdout, env, expected, n_calls):
    """[sweep, finding 4's class] A failing squeue is retried, then Slurm's SLURM_JOB_*_TIME is used."""
    calls = _fake_squeue(tmp_path, monkeypatch, rc=rc, stdout=stdout, stderr="Socket timed out on send/recv")
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    for k in ("SLURM_JOB_START_TIME", "SLURM_JOB_END_TIME"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    start, end, source = R.slurm_job_times()
    assert source == expected
    assert len(calls.read_text().splitlines()) == n_calls
    if expected == "env":
        assert (start, end) == (1765000000.0, 1765014400.0)
    elif expected == "none":
        assert (start, end) == (None, None)
    else:
        assert end - start == 4 * 3600


def _slurm_env(monkeypatch, *, qos=None, start=None, end=None):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    for k, v in (("SLURM_JOB_QOS", qos), ("SLURM_JOB_START_TIME", start), ("SLURM_JOB_END_TIME", end)):
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, str(v))


def _schedule(seg):
    return [_dt.datetime.fromisoformat(x).timestamp() for x in seg["checkpoint_schedule"]]


@pytest.mark.parametrize("qos", [None, "debug_preempt"])
def test_unknown_job_end_checkpoints_every_20_min_from_segment_start(env, monkeypatch, capsys, qos):
    """[sweep, finding 4's class] Inside Slurm with no readable end time (squeue down, no SLURM_JOB_END_TIME),
    the segment warns and checkpoints every 20 min from its own start, whatever the QOS default (a 30-min
    debug_preempt job would otherwise get its first checkpoint only at 115 min) or the manifest (here off)."""
    _fake_squeue(env["tmp"], monkeypatch, rc=1, stderr="Socket timed out on send/recv")
    _slurm_env(monkeypatch, qos=qos)
    t0 = time.time()
    assert run_until_complete(manifest(env, checkpoint_every=None))[-1].status == "complete"
    t1 = time.time()
    seg = R.load_state(run_dir(env))["segments"][0]
    assert seg["checkpoint_schedule"], "no stop and no checkpoint: a time-limit kill would lose the segment"
    assert seg["job_end_unknown"] is True and seg["job_times_source"] == "none"
    sched = _schedule(seg)
    assert t0 - 1 <= sched[0] - 60 * R.PREEMPT_EVERY_MIN <= t1
    assert round(sched[1] - sched[0]) == 60 * R.PREEMPT_EVERY_MIN
    assert "end time could not be read" in capsys.readouterr().out


def test_known_job_end_hourly_default_from_job_start(env, monkeypatch, capsys):
    """Default schedule outside a preempt QOS: hourly from the job's start; no warning when the end is known
    (here from SLURM_JOB_END_TIME, squeue being down)."""
    _fake_squeue(env["tmp"], monkeypatch, rc=1, stderr="Socket timed out on send/recv")
    job_start = int(time.time()) - 60
    _slurm_env(monkeypatch, qos="interactive", start=job_start, end=job_start + 4 * 3600)
    run_until_complete(manifest(env))
    seg = R.load_state(run_dir(env))["segments"][0]
    assert seg["job_end_unknown"] is False and seg["job_times_source"] == "env"
    assert seg["stop_at"] is not None
    # 1 h, 2 h, 3 h after the job start; the 4 h mark is past the stop at end - 5 min
    assert [round(t - job_start) for t in _schedule(seg)] == [3600, 7200, 10800]
    assert "end time could not be read" not in capsys.readouterr().out


def test_preempt_qos_keeps_115_then_20_min(env, monkeypatch):
    """USER 2026-12-11: preempt jobs keep 115 min, then every 20 min."""
    _fake_squeue(env["tmp"], monkeypatch, rc=1, stderr="Socket timed out on send/recv")
    job_start = int(time.time()) - 60
    _slurm_env(monkeypatch, qos="gpu_preempt", start=job_start, end=job_start + 3 * 3600)
    run_until_complete(manifest(env))
    sched = [round(t - job_start) for t in _schedule(R.load_state(run_dir(env))["segments"][0])]
    assert sched[:3] == [115 * 60, 135 * 60, 155 * 60]


def test_late_segment_skips_past_schedule_times(env, monkeypatch):
    """A segment starting 3.5 h into a job takes the next hourly time (4 h), not an immediate checkpoint for
    each of the 1 h / 2 h / 3 h times already past."""
    _fake_squeue(env["tmp"], monkeypatch, rc=1, stderr="Socket timed out on send/recv")
    job_start = int(time.time()) - int(3.5 * 3600)
    _slurm_env(monkeypatch, qos="regular", start=job_start, end=job_start + 6 * 3600)
    run_until_complete(manifest(env))
    seg = R.load_state(run_dir(env))["segments"][0]
    assert [round(t - job_start) for t in _schedule(seg)] == [4 * 3600, 5 * 3600]
    assert not [s for s in seg["signals_sent"] if s[1] == "schedule"]


def test_no_fallback_outside_slurm(env, monkeypatch, capsys):
    """Outside Slurm (laptop, workstation) there is no job end to miss: no warning, job_end_unknown False."""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    run_until_complete(manifest(env))
    seg = R.load_state(run_dir(env))["segments"][0]
    assert seg["job_end_unknown"] is False and seg["job_times_source"] == "none"
    assert "end time could not be read" not in capsys.readouterr().out


def test_unparsable_squeue_times_fall_back_to_env(tmp_path, monkeypatch):
    """squeue succeeding with times this parser cannot read (SLURM_TIME_FORMAT=relative) still uses
    SLURM_JOB_START_TIME / SLURM_JOB_END_TIME for those fields."""
    _fake_squeue(tmp_path, monkeypatch, rc=0, stdout="Ystday 10:00|Tomorr 02:00")
    _slurm_env(monkeypatch, start=1765000000, end=1765014400)
    assert R.slurm_job_times() == (1765000000.0, 1765014400.0, "env")


def test_unknown_end_with_known_start_counts_from_the_segment(env, monkeypatch):
    """squeue gives a readable start but no end ('Unknown'), no SLURM_JOB_END_TIME, regular QOS, default
    schedule: the fallback is every 20 min (not the 60 min default) from the segment's start (not the job's:
    from a job start 3 h 7 min ago the next 20-min mark would come 13 min after the segment starts)."""
    job_start = time.time() - (3 * 3600 + 7 * 60)
    start_s = _dt.datetime.fromtimestamp(job_start).strftime("%Y-%m-%dT%H:%M:%S")
    _fake_squeue(env["tmp"], monkeypatch, rc=0, stdout=f"{start_s}|Unknown")
    _slurm_env(monkeypatch, qos="regular")
    t0 = time.time()
    run_until_complete(manifest(env))
    t1 = time.time()
    seg = R.load_state(run_dir(env))["segments"][0]
    assert seg["job_end_unknown"] is True and seg["job_times_source"] == "squeue"
    sched = _schedule(seg)
    assert t0 - 1 <= sched[0] - 60 * R.PREEMPT_EVERY_MIN <= t1
    assert round(sched[1] - sched[0]) == 60 * R.PREEMPT_EVERY_MIN


def test_stale_env_job_times_are_ignored(env, monkeypatch, capsys):
    """A SLURM_JOB_END_TIME in the past (a stale environment value, squeue being down) is treated as unknown,
    and SLURM_JOB_START_TIME with it: a stop file left by an earlier incarnation (written after that stale
    start) must not refuse the segment."""
    _fake_squeue(env["tmp"], monkeypatch, rc=1, stderr="Socket timed out on send/recv")
    _slurm_env(monkeypatch, qos="regular", start=int(time.time()) - 7200, end=int(time.time()) - 600)
    stop = env["tmp"] / "STOP"
    stop.touch()
    old = time.time() - 3600
    os.utime(stop, (old, old))
    monkeypatch.setenv(R.STOP_FILE_ENV, str(stop))
    assert run_until_complete(manifest(env))[-1].status == "complete"
    seg = R.load_state(run_dir(env))["segments"][0]
    assert seg["job_end_unknown"] is True and seg["stop_at"] is None and seg["job_times_source"] == "none"
    assert "it is in the past" in capsys.readouterr().out


def test_squeue_end_in_the_past_means_not_enough_time(env, monkeypatch):
    """An end time from squeue is real even when it has passed (the job is in its kill grace period): the
    segment exits as 'not enough time left to start' (exit 75) instead of launching WarpX without a stop."""
    now = time.time()
    start, end = (_dt.datetime.fromtimestamp(x).strftime("%Y-%m-%dT%H:%M:%S") for x in (now - 3600, now - 20))
    _fake_squeue(env["tmp"], monkeypatch, rc=0, stdout=f"{start}|{end}")
    _slurm_env(monkeypatch, qos="regular")
    res = R.run_resumable(manifest(env))
    assert res.status == "checkpointed" and res.exit_code == R.EXIT_CHECKPOINTED
    assert "not enough time" in res.detail
    assert R.load_state(run_dir(env))["segments"] == []


def test_lock_is_reentrant_within_a_process(tmp_path):
    """run_resumable takes the lock, the segment inside ergoExo finds it held: only the first call took it,
    and one release frees it."""
    assert R.acquire_lock(tmp_path) is True
    assert R.acquire_lock(tmp_path) is False
    assert R.lock_holder(tmp_path / R.LOCK_DIR)[1]["pid"] == os.getpid()
    R.release_lock(tmp_path)
    assert R.lock_holder(tmp_path / R.LOCK_DIR) is None
    R.release_lock(tmp_path)  # idempotent


def test_lock_held_from_before_mlflow_until_the_end(env, monkeypatch):
    """The lock is taken before ergoExo starts (so before any MLflow call) and is still the same lock while
    the segment's post-processing runs; it is free afterwards."""
    import adept
    from adept.warpx.base import BaseWarpX

    seen = {}
    real_setup, real_post = adept.ergoExo.setup, BaseWarpX.post_process

    def setup_probe(self, *a, **k):
        seen["at_setup"] = R.lock_holder(run_dir(env) / R.LOCK_DIR)
        return real_setup(self, *a, **k)

    def post_probe(self, *a, **k):
        seen["at_post"] = R.lock_holder(run_dir(env) / R.LOCK_DIR)
        return real_post(self, *a, **k)

    monkeypatch.setattr(adept.ergoExo, "setup", setup_probe)
    monkeypatch.setattr(BaseWarpX, "post_process", post_probe)
    assert R.run_resumable(manifest(env)).status == "complete"
    assert seen["at_setup"] is not None and seen["at_setup"][1]["pid"] == os.getpid()
    assert seen["at_post"] is not None and seen["at_post"][0] == seen["at_setup"][0]
    assert R.lock_holder(run_dir(env) / R.LOCK_DIR) is None


def test_live_holder_refused_before_mlflow_is_reopened(env):
    """[sweep, finding 8's class] A second driver on a simulation another process is running must not
    reopen (and then fail) its MLflow run: the run stays KILLED (checkpointed), not FAILED."""
    first = R.run_resumable(manifest(env, stop_after=0.01))
    assert first.status == "checkpointed"
    lock_dir = run_dir(env) / R.LOCK_DIR
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (lock_dir / str(R._lock_head(lock_dir) + 1)).write_text(
            json.dumps({"job_id": None, "host": socket.gethostname(), "pid": holder.pid, "restart_count": 0})
        )
        with pytest.raises(RuntimeError, match="is locked by"):
            R.run_resumable(manifest(env, stop_after=0.01))
    finally:
        holder.kill()
        holder.wait()
    assert mlflow_run(first.mlflow_run_id).info.status == "KILLED"


@pytest.mark.parametrize(
    ("names", "extra", "match"),
    [
        ("diag1 p", "p.format = plotfile\np.file_prefix = diags/diag\n", "plus digits"),
        (
            "diag1 c q",
            "c.format = checkpoint\nc.file_prefix = diags/c\nq.format = plotfile\nq.file_prefix = diags/c1\n",
            "plus digits",
        ),
        ("diag1 p", "p.format = plotfile\np.file_prefix = diags/diag1\n", "share the file prefix"),
    ],
)
def test_prepare_deck_rejects_ambiguous_prefixes(names, extra, match):
    """[sweep, finding 3] Output names that could belong to two diagnostics are refused up front."""
    deck = DECK.replace("diagnostics.diags_names = diag1", f"diagnostics.diags_names = {names}") + extra
    with pytest.raises(ValueError, match=match):
        R.prepare_deck(_deck.parse_deck(deck))


def test_prepare_deck_accepts_openpmd_prefix_extended_by_plotfile():
    """An openPMD prefix is its own directory, so a plotfile prefix that extends it is unambiguous."""
    deck = DECK.replace("diagnostics.diags_names = diag1", "diagnostics.diags_names = diag1 p")
    R.prepare_deck(_deck.parse_deck(deck + "p.format = plotfile\np.file_prefix = diags/diag12\n"))


def test_lock_not_shared_with_another_thread(tmp_path):
    """Re-entrancy is per thread: another thread of the same process is refused, not let in."""
    assert R.acquire_lock(tmp_path) is True
    err = {}

    def other():
        try:
            R.acquire_lock(tmp_path)
        except RuntimeError as e:
            err["e"] = str(e)

    th = threading.Thread(target=other)
    th.start()
    th.join()
    try:
        assert "another thread" in err.get("e", "")
    finally:
        R.release_lock(tmp_path)


@pytest.mark.parametrize("end", ["checkpointed", "complete"])
def test_lock_held_until_run_resumable_finishes(env, monkeypatch, end):
    """The segment must not release a lock run_resumable took: it is still held when run_resumable marks the
    MLflow run KILLED (checkpointed) and when it saves the 'complete' state."""
    from adept import patched_mlflow as pm

    seen = []
    real_terminated, real_save = pm.tracking.MlflowClient.set_terminated, R.save_state

    def terminated_probe(self, *a, **k):
        seen.append(R.lock_holder(run_dir(env) / R.LOCK_DIR))
        return real_terminated(self, *a, **k)

    def save_probe(rd, state):
        if state.get("status") == "complete":
            seen.append(R.lock_holder(Path(rd) / R.LOCK_DIR))
        return real_save(rd, state)

    monkeypatch.setattr(pm.tracking.MlflowClient, "set_terminated", terminated_probe)
    monkeypatch.setattr(R, "save_state", save_probe)
    res = R.run_resumable(manifest(env, stop_after=0.01 if end == "checkpointed" else None))
    assert res.status == end
    assert seen and all(h is not None and h[1]["pid"] == os.getpid() for h in seen), seen
    assert R.lock_holder(run_dir(env) / R.LOCK_DIR) is None


@pytest.mark.parametrize(
    ("block", "qos", "expected"),
    [
        ({}, None, (60.0, 60.0)),
        ({}, "gpu_preempt", (115.0, 20.0)),
        ({"checkpoint_first_after": 30}, None, (30.0, 60.0)),  # every keeps its default
        ({"checkpoint_first_after": 30}, "gpu_preempt", (30.0, 20.0)),
        ({"checkpoint_every": 10}, None, (10.0, 10.0)),  # first = every
        ({"checkpoint_every": None}, None, (None, None)),  # off
        ({"checkpoint_every": None, "checkpoint_first_after": 45}, None, (45.0, None)),  # one checkpoint
    ],
)
def test_schedule_keys_default_independently(block, qos, expected):
    """A schedule key left out takes the QOS default; only an explicit null turns periodic checkpoints off."""
    rcfg = R.RestartConfig.from_warpx_cfg({"restart": block})
    assert rcfg.schedule_minutes(qos) == expected


def test_overdue_scheduled_checkpoints_coalesce(tmp_path):
    """Several scheduled times that fell due before WarpX was ready produce one SIGUSR2, not one each."""

    class FakeProc:
        def __init__(self):
            self.sent = []

        def poll(self):
            return None

        def send_signal(self, sig):
            self.sent.append(sig)

    now = time.time()
    mon = R.SegmentMonitor(
        run_dir=tmp_path,
        chk_prefix="restart/chk",
        schedule=[now - 30, now - 20, now - 10, now + 3600],
        stop_at=None,
        stop_file=None,
        trusted_steps=set(),
        poll=0.01,
        prune_every=1e9,
    )
    proc = FakeProc()
    mon.start(proc)
    time.sleep(0.1)
    assert proc.sent == [], "nothing before WarpX is ready"
    mon.on_stdout_line("STEP 1 ends. TIME = 1e-15 DT = 1e-15")
    time.sleep(0.2)
    mon.stop()
    assert proc.sent == [R.CHECKPOINT_SIGNAL]


_SCRAPING_DECK = (
    "diagnostics.diags_names = diag1 scr\n"
    "diag1.diag_type = Full\ndiag1.format = openpmd\ndiag1.intervals = 10\n"
    "scr.diag_type = BoundaryScraping\nscr.format = openpmd\nscr.file_prefix = diags/scr\n"
)


def test_rewind_moves_boundary_scraping_dumps_in_edge_dirs(tmp_path):
    """#398 review (P1): BoundaryScraping writes <prefix>/particles_at_<edge>/openpmd_<step>.h5. A restart from
    step 20 must move the later dumps of every edge, including an off-cadence one flushed by an interrupted
    stop (35), and keep the earlier ones."""
    edges = {"zlo": [20, 35], "zhi": [10, 40]}
    for edge, steps in edges.items():
        d = tmp_path / "diags/scr" / f"particles_at_{edge}"
        d.mkdir(parents=True)
        for st in steps:
            (d / f"openpmd_{st:06d}.h5").write_bytes(b"x")
    rew = R.rewind_outputs(tmp_path, _deck.parse_deck(_SCRAPING_DECK), 20, tmp_path / "rewound/segment-003")
    assert rew["moved"] == 2
    left = sorted(str(p.relative_to(tmp_path)) for p in (tmp_path / "diags/scr").rglob("*.h5"))
    assert left == ["diags/scr/particles_at_zhi/openpmd_000010.h5", "diags/scr/particles_at_zlo/openpmd_000020.h5"]
    aside = sorted(str(p.relative_to(tmp_path / "rewound/segment-003")) for p in tmp_path.rglob("rewound/**/*.h5"))
    assert aside == ["diags/scr/particles_at_zhi/openpmd_000040.h5", "diags/scr/particles_at_zlo/openpmd_000035.h5"]


def test_rewound_scraping_dataset_excludes_discarded_records(tmp_path):
    """#398 review (P1), end to end on real openPMD particle data (the smoke-1d dumps at steps 0/50/100 stand in
    for one edge's scraping series): after a rewind to step 50, SCRAPED/<species>/<edge>.nc built by
    io.save_run_datasets equals the dataset of a series holding only steps 0 and 50."""
    import xarray as xr

    from adept.warpx import io as wio

    src = FIXTURE_RUN / "diags" / "diag1"
    run, ref = tmp_path / "run", tmp_path / "ref"
    for root, steps in ((run, (0, 50, 100)), (ref, (0, 50))):
        edge = root / "diags/scr/particles_at_zlo"
        edge.mkdir(parents=True)
        for st in steps:
            shutil.copy(src / f"openpmd_{st:06d}.h5", edge / f"openpmd_{st:06d}.h5")
    R.rewind_outputs(run, _deck.parse_deck(_SCRAPING_DECK), 50, run / "rewound/segment-002")
    species = wio.list_species(ref / "diags/scr/particles_at_zlo")
    assert species, "the fixture dumps should contain particles"
    rels = [f"SCRAPED/{sp}/zlo" for sp in species]
    wio.save_run_datasets(run, tmp_path / "out-run", diagnostics=rels)
    wio.save_run_datasets(ref, tmp_path / "out-ref", diagnostics=rels)
    for rel in rels:
        got, want = tmp_path / "out-run" / f"{rel}.nc", tmp_path / "out-ref" / f"{rel}.nc"
        assert want.is_file(), f"reference {rel}.nc was not written"
        with xr.open_dataset(got) as a, xr.open_dataset(want) as b:
            xr.testing.assert_equal(a.load(), b.load())
