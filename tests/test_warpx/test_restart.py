"""Checkpoint/restart mode of the WarpX wrapper (adept.warpx.restart).

End-to-end tests drive ``run_resumable`` -> ``ergoExo`` -> ``BaseWarpX`` with
``fake_warpx.py`` standing in for the binary and a throwaway SQLite MLflow
store, so they run anywhere. Pass criteria are exact: a run split into
segments must produce the same reduced-table steps and dump iterations as an
uninterrupted run.
"""

from __future__ import annotations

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
