"""Checkpoint/restart for the WarpX wrapper.

A long WarpX run is split into *segments*: one segment per invocation of the
same manifest (one Slurm job, one interactive session). Every segment runs in
the same, stable run directory, restarts WarpX from the newest complete
checkpoint, and either reaches the end of the simulation or stops at a fresh
checkpoint so the next segment can continue.

What a segment does (see :class:`RestartContext`):

1. Takes an exclusive lock on the run directory and checks the MLflow run
   (one MLflow run per simulation; a segment refuses to run under any other).
2. Picks the restart source: the newest checkpoint with complete payload
   (``Level_<n>/DM`` written after all field and particle data) *and*
   evidence that WarpX finished writing it (WarpX exited 0 afterwards, a newer
   checkpoint exists, or a later ``STEP`` line was printed). Anything else is
   renamed ``*.incomplete`` and never used.
3. Rewinds the outputs to that step: reduced-diagnostic rows and openPMD /
   plotfile / histogram dumps written after the checkpoint are moved into
   ``rewound/segment-<k>/`` (WarpX replays those steps).
4. Runs WarpX with ``amr.restart=<checkpoint>`` on the command line, so the
   ``inputs`` file is identical across segments. While it runs, a monitor
   thread sends ``SIGUSR2`` (checkpoint and continue) on the wall-clock
   checkpoint schedule and ``SIGUSR1`` (checkpoint and stop) when the stop
   file appears (written by the job's preemption sentinel) or the Slurm job is
   about to end. It also deletes all but the newest complete checkpoint.
5. Classifies the result: the simulation reached its end (post-processing
   follows), or it stopped at a checkpoint (:class:`WarpxCheckpointed` is
   raised; the driver exits :data:`EXIT_CHECKPOINTED` and resubmits).

The deck is adjusted for this mode by :func:`prepare_deck`: a signal-only
checkpoint diagnostic (unless the deck already defines one),
``warpx.break_signals = TERM USR1``, ``warpx.checkpoint_signals = USR2`` and
``dump_last_timestep = 0`` on field diagnostics, so a stop does not add an
off-cadence field dump. Diagnostic cadences are absolute step numbers in
WarpX, so restarted series line up with an uninterrupted run.

WarpX checkpoints do not contain RNG state: with collisions or other
stochastic physics a restarted run is statistically, not bitwise, equivalent
to an uninterrupted one.
"""

from __future__ import annotations

import atexit
import contextlib
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from . import deck as _deck

# Exit status a driver returns when the simulation stopped at a checkpoint and
# should be resubmitted (sysexits.h EX_TEMPFAIL, "try again later").
EXIT_CHECKPOINTED = 75

STATE_FILE = "adept_restart.json"
LOCK_DIR = ".adept_restart.lock"
BASE_DECK_FILE = "inputs.base"
SEGMENTS_DIR = "segments"
REWOUND_DIR = "rewound"
DEFAULT_CHK_DIAG = "adept_chk"
DEFAULT_CHK_PREFIX = "restart/chk"
STOP_FILE_ENV = "ADEPT_WARPX_STOP_FILE"
# Stop files older than the job (or segment) start by more than this are ignored (Lustre vs node clock skew).
STOP_FILE_SKEW_S = 10.0
# Exit statuses of a WarpX killed by Slurm (SIGTERM / SIGKILL, directly or via srun as 128 + signal).
KILL_EXIT_CODES = frozenset(
    {-int(signal.SIGTERM), -int(signal.SIGKILL), 128 + int(signal.SIGTERM), 128 + int(signal.SIGKILL)}
)
# Seconds between monitor checks (tests shorten it).
POLL_ENV = "ADEPT_WARPX_RESTART_POLL"

STOP_SIGNAL = signal.SIGUSR1  # WarpX: checkpoint (dump_last_timestep) and stop
CHECKPOINT_SIGNAL = signal.SIGUSR2  # WarpX: checkpoint and continue
END_KEYS = ("max_step", "stop_time")

# WarpX checkpoints do not store random-number state, and a restart reseeds from warpx.random_seed. A
# segment that restarts from a checkpoint therefore gets its own seed on the command line,
# base + SEED_STRIDE * (k - 1) for segment k (base = the deck's integer seed; "default" = 1, as in WarpX),
# so segments do not replay the same random sequence (USER 2026-12-10). WarpX parses the seed with
# std::stoi and seeds rank r with (r + 1) * n (CPU) and (r + 1 + nprocs) * n (GPU).
SEED_STRIDE = 1_000_003
SEED_MAX = 2**31 - 1


def segment_seed(deck_seed: Any, k: int) -> int | None:
    """The ``warpx.random_seed`` for segment ``k`` restarting from a checkpoint, or None to keep the
    deck's value (``random``: WarpX already draws a new seed at every start)."""
    s = "default" if deck_seed is None else str(deck_seed).strip().strip("'\"")
    if s == "random":
        return None
    if s == "default":
        base = 1
    else:
        try:
            base = int(s)
        except ValueError:
            raise ValueError(
                f'warpx.random_seed = {deck_seed!r}: WarpX accepts "default", "random" or an integer > 0'
            ) from None
        if base <= 0:
            raise ValueError(f"warpx.random_seed = {deck_seed!r} must be > 0")
    seed = base + SEED_STRIDE * (k - 1)
    if seed > SEED_MAX:
        raise ValueError(f"segment {k} seed {seed} exceeds WarpX's limit {SEED_MAX} (deck seed {base})")
    return seed


# Preempt QOS defaults (minutes): first checkpoint just before the 2 h
# guaranteed window ends, then every 20 min (USER 2026-12-09).
PREEMPT_FIRST_AFTER_MIN = 115.0
PREEMPT_EVERY_MIN = 20.0
# Every other job checkpoints hourly by default (USER 2026-12-11), counted from the job's start.
DEFAULT_FIRST_AFTER_MIN = 60.0
DEFAULT_EVERY_MIN = 60.0

_RESTART_KEYS = {
    "enabled",
    "run_dir",
    "checkpoint_first_after",
    "checkpoint_every",
    "stop_before_end",
    "stop_after",
    "stop_file",
    "max_segments",
    "min_start_minutes",
}

_STEP_ENDS_RE = re.compile(r"^STEP (\d+) ends", re.MULTILINE)
_OPENPMD_ITER_RE = re.compile(r"^openpmd_(\d+)\.(?:h5|json|bp|bp4|bp5)$")
_RUN_NAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_.\-]+")


class WarpxCheckpointed(Exception):
    """The segment stopped at a checkpoint; re-run the same manifest to continue.

    Raised from ``BaseWarpX.__call__``. Drivers that use
    :func:`run_resumable` turn it into :data:`EXIT_CHECKPOINTED`; any other
    driver sees it as an error (MLflow marks the run FAILED) whose message says
    to re-run.
    """

    def __init__(self, run_dir: Path, step: int | None, reason: str):
        self.run_dir = Path(run_dir)
        self.step = step
        self.reason = reason
        super().__init__(
            f"WarpX stopped at a checkpoint (step {step}, reason: {reason}); the simulation is not "
            f"finished. Re-run the same manifest to resume from {self.run_dir}."
        )


# ---------------------------------------------------------------------------
# configuration


@dataclass(frozen=True)
class RestartConfig:
    """``warpx.restart`` manifest block. Times are in minutes."""

    run_dir: str | None = None
    checkpoint_first_after: float | None = None
    checkpoint_every: float | None = None
    stop_before_end: float = 5.0
    stop_after: float | None = None
    stop_file: str | None = None
    max_segments: int = 50
    min_start_minutes: float = 5.0
    # Which schedule keys the manifest gave (a key left out takes the QOS default; null turns it off).
    first_after_set: bool = False
    every_set: bool = False

    @classmethod
    def from_warpx_cfg(cls, warpx_cfg: dict) -> RestartConfig | None:
        block = warpx_cfg.get("restart")
        if block is None or block is False:
            return None
        if block is True:
            block = {}
        if not isinstance(block, dict):
            raise ValueError(f"warpx.restart must be a mapping, got {type(block).__name__}")
        unknown = set(block) - _RESTART_KEYS
        if unknown:
            raise ValueError(f"Unknown warpx.restart keys: {sorted(unknown)} (allowed: {sorted(_RESTART_KEYS)})")
        if not block.get("enabled", True):
            return None

        def _opt_float(key: str) -> float | None:
            v = block.get(key)
            if v is None:
                return None
            v = float(v)
            if v <= 0:
                raise ValueError(f"warpx.restart.{key} must be > 0 minutes (or null), got {v}")
            return v

        return cls(
            run_dir=block.get("run_dir"),
            checkpoint_first_after=_opt_float("checkpoint_first_after"),
            checkpoint_every=_opt_float("checkpoint_every"),
            stop_before_end=float(block.get("stop_before_end", 5.0)),
            stop_after=_opt_float("stop_after"),
            stop_file=block.get("stop_file"),
            max_segments=int(block.get("max_segments", 50)),
            min_start_minutes=float(block.get("min_start_minutes", 5.0)),
            first_after_set="checkpoint_first_after" in block,
            every_set="checkpoint_every" in block,
        )

    def schedule_minutes(self, qos: str | None) -> tuple[float | None, float | None]:
        """``(first_after, every)`` for this job. Defaults: 115 / 20 min in a preempt QOS, else hourly. A key the
        manifest gives replaces its default (``checkpoint_every: null`` turns periodic checkpoints off); with
        only ``checkpoint_every`` given, the first checkpoint comes ``checkpoint_every`` after the start."""
        preempt = bool(qos and "preempt" in qos.lower())
        default_first, default_every = (
            (PREEMPT_FIRST_AFTER_MIN, PREEMPT_EVERY_MIN) if preempt else (DEFAULT_FIRST_AFTER_MIN, DEFAULT_EVERY_MIN)
        )
        every = self.checkpoint_every if self.every_set else default_every
        if self.first_after_set:
            first = self.checkpoint_first_after
        else:
            first = self.checkpoint_every if self.every_set else default_first
        return first, every


def resolve_run_dir(cfg: dict, rcfg: RestartConfig) -> Path:
    """The stable run directory: ``warpx.restart.run_dir``, else
    ``<warpx.run_root>/<experiment>/<run name>`` (resolved against the cwd)."""
    if rcfg.run_dir:
        return Path(rcfg.run_dir).expanduser().resolve()
    warpx_cfg = cfg.get("warpx", {})
    ml = cfg.get("mlflow") or {}
    exp, run = ml.get("experiment"), ml.get("run")
    if not exp or not run:
        raise ValueError("warpx.restart needs mlflow.experiment and mlflow.run (or warpx.restart.run_dir)")
    root = Path(warpx_cfg.get("run_root", "./checkpoints")).expanduser().resolve()
    return root / _RUN_NAME_SANITIZE_RE.sub("_", str(exp)) / _RUN_NAME_SANITIZE_RE.sub("_", str(run))


# ---------------------------------------------------------------------------
# deck preparation


def _as_list(v: Any) -> list:
    return [] if v is None else (list(v) if isinstance(v, list) else [v])


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _signal_name(s: Any) -> str:
    name = str(s).strip().upper()
    return name[3:] if name.startswith("SIG") else name


@dataclass(frozen=True)
class PreparedDeck:
    deck: _deck.Deck  # what WarpX runs
    chk_diag: str
    chk_prefix: str  # relative to the run dir, e.g. "restart/chk"
    injected_chk: bool
    notes: tuple[str, ...] = ()


def prepare_deck(base: _deck.Deck) -> PreparedDeck:
    """Validate a deck for restart mode and return the deck WarpX runs.

    Raises ``ValueError`` for decks restart mode cannot run correctly.
    """
    deck: _deck.Deck = {k: (list(v) if isinstance(v, list) else v) for k, v in base.items()}
    notes: list[str] = []
    errors: list[str] = []

    for key in END_KEYS:
        if key in deck and not _is_number(deck[key]):
            errors.append(f"{key} must be a literal number in restart mode (got {deck[key]!r})")
    if not any(k in deck for k in END_KEYS):
        errors.append("restart mode needs max_step or stop_time in the deck")
    verbose = deck.get("warpx.verbose", 1)
    if _is_number(verbose) and int(verbose) == 0:
        errors.append("warpx.verbose = 0: restart mode reads WarpX's STEP lines; set warpx.verbose = 1")
    try:
        segment_seed(deck.get("warpx.random_seed"), 1)
    except ValueError as e:
        errors.append(str(e))

    names = [str(n) for n in _as_list(deck.get("diagnostics.diags_names"))]
    reduced = [str(n) for n in _as_list(deck.get("warpx.reduced_diags_names"))]
    for key in [*(f"{n}.file_prefix" for n in names), "reduced_diags.path", *(f"{rd}.path" for rd in reduced)]:
        v = deck.get(key)
        if v is not None and _escapes_run_dir(v):
            errors.append(
                f"{key} = {v!r}: restart mode keeps every output inside the run directory (it rewinds and "
                "rotates them there); use a relative path without '..'"
            )
    fmt = {n: str(deck.get(f"{n}.format") or "plotfile").lower() for n in names}
    dtype = {n: str(deck.get(f"{n}.diag_type") or "Full") for n in names}
    chk = [n for n in names if fmt[n] == "checkpoint"]
    has_scraping = any(dtype[n] == "BoundaryScraping" for n in names)

    if len(chk) > 1:
        errors.append(f"more than one checkpoint diagnostic ({chk}); restart mode needs exactly one")
    if chk:
        chk_name = chk[0]
        chk_prefix = str(deck.get(f"{chk_name}.file_prefix") or f"diags/{chk_name}")
        dlt = deck.get(f"{chk_name}.dump_last_timestep")
        if dlt is not None and str(dlt).strip().lower() in ("0", "false"):
            errors.append(f"{chk_name}.dump_last_timestep = 0: the checkpoint must be written on a stop signal")
        intervals = str(deck.get(f"{chk_name}.intervals", "0")).strip()
        if has_scraping and intervals not in ("0", "-1"):
            errors.append(
                f"{chk_name}.intervals = {intervals} with a BoundaryScraping diagnostic: step-cadence checkpoints "
                "do not flush (or save) the scraping buffer, so a restart from one loses scraped particles. "
                "Set the interval to 0 and use warpx.restart.checkpoint_every."
            )
        injected = False
    else:
        chk_name, chk_prefix, injected = DEFAULT_CHK_DIAG, DEFAULT_CHK_PREFIX, True
        deck["diagnostics.diags_names"] = [*names, chk_name] if names else chk_name
        deck[f"{chk_name}.diag_type"] = "Full"
        deck[f"{chk_name}.format"] = "checkpoint"
        deck[f"{chk_name}.intervals"] = 0
        deck[f"{chk_name}.file_prefix"] = chk_prefix
        deck[f"{chk_name}.file_min_digits"] = 9
        deck[f"{chk_name}.dump_last_timestep"] = 1
        notes.append(f"added checkpoint diagnostic {chk_name} -> {chk_prefix}<step> (signal-triggered only)")

    for n in names:
        if n in chk:
            continue
        if dtype[n] in ("BackTransformed", "TimeAveraged"):
            errors.append(f"{n}: diag_type {dtype[n]} keeps state that WarpX checkpoints do not save")
            continue
        enc = str(deck.get(f"{n}.openpmd_encoding") or "f").strip().lower()
        if fmt[n] == "openpmd" and enc in ("g", "v"):  # BoundaryScraping included
            errors.append(f"{n}.openpmd_encoding = {enc}: a restart recreates the single series file; use f")
        if dtype[n] == "BoundaryScraping":
            continue  # keep dump_last_timestep: a stop flushes the scraping buffer
        dlt = deck.get(f"{n}.dump_last_timestep")
        if dlt is None:
            deck[f"{n}.dump_last_timestep"] = 0
            notes.append(f"{n}.dump_last_timestep = 0 (no off-cadence dump at stops)")
        elif str(dlt).strip().lower() not in ("0", "false"):
            errors.append(
                f"{n}.dump_last_timestep = {dlt}: every checkpoint stop would add an off-cadence dump; "
                "remove it or set 0 (restart from the final checkpoint to recover a final-step dump)"
            )

    for rd in [str(n) for n in _as_list(deck.get("warpx.reduced_diags_names"))]:
        if str(deck.get(f"{rd}.type")) == "FieldProbe" and str(deck.get(f"{rd}.integrate", 0)).strip() in ("1", "true"):
            errors.append(f"{rd}: integrating FieldProbe state is not saved in checkpoints")

    brk = [_signal_name(s) for s in _as_list(deck.get("warpx.break_signals"))]
    ckp = [_signal_name(s) for s in _as_list(deck.get("warpx.checkpoint_signals"))]
    for s in ("TERM", "USR1"):
        if s not in brk:
            brk.append(s)
    if "USR2" not in ckp:
        ckp.append("USR2")
    both = sorted(set(brk) & set(ckp))
    if both:
        errors.append(f"signals {both} are in both warpx.break_signals and warpx.checkpoint_signals")
    deck["warpx.break_signals"] = brk if len(brk) > 1 else brk[0]
    deck["warpx.checkpoint_signals"] = ckp if len(ckp) > 1 else ckp[0]
    errors.extend(_ambiguous_prefix_errors(deck))

    if errors:
        raise ValueError("WarpX deck is not restart-safe:\n  - " + "\n  - ".join(errors))
    return PreparedDeck(deck=deck, chk_diag=chk_name, chk_prefix=chk_prefix, injected_chk=injected, notes=tuple(notes))


def _ambiguous_prefix_errors(deck: _deck.Deck) -> list[str]:
    """Plotfile and checkpoint outputs are named ``<prefix><step digits>`` side by side. If two diagnostics
    share a prefix, or another diagnostic's prefix is a plotfile/checkpoint prefix plus digits (``diag`` and
    ``diag1``), a name such as ``diag1000060`` belongs to either, and a rewind could keep or move the wrong
    output. (An openPMD prefix is its own directory, so ``diag1`` openPMD beside ``diag12`` plotfiles is fine.)"""
    names = [str(n) for n in _as_list(deck.get("diagnostics.diags_names"))]
    fmt = {n: str(deck.get(f"{n}.format") or "plotfile").lower() for n in names}
    pfx = {n: PurePosixPath(str(deck.get(f"{n}.file_prefix") or f"diags/{n}").strip().strip("'\"")) for n in names}
    errors = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pa, pb = pfx[a], pfx[b]
            if pa.parent != pb.parent:
                continue
            if pa.name == pb.name:
                errors.append(f"{a} and {b} share the file prefix {str(pa)!r}")
                continue
            short, long_ = (a, b) if len(pa.name) < len(pb.name) else (b, a)
            ps, pl = pfx[short], pfx[long_]
            if (
                fmt[short] in ("plotfile", "checkpoint")
                and pl.name.startswith(ps.name)
                and pl.name[len(ps.name) :].isdigit()
            ):
                errors.append(
                    f"{short}.file_prefix {str(ps)!r} ({fmt[short]}) plus digits is {long_}'s prefix {str(pl)!r}: "
                    f"an output named like {ps.name}{pl.name[len(ps.name) :]}000100 could belong to either; rename one"
                )
    return errors


def _escapes_run_dir(path: Any) -> bool:
    p = PurePosixPath(str(path).strip().strip("'\""))
    return p.is_absolute() or ".." in p.parts


def normalize_deck(deck: _deck.Deck) -> _deck.Deck:
    """The deck as it reads back from its rendered text (a one-element list becomes a scalar, as parse does),
    so a deck built from overrides compares equal to the stored ``inputs.base``."""
    return _deck.parse_deck(_deck.render_deck(deck))


def deck_end(deck: _deck.Deck) -> dict[str, float | int | None]:
    return {k: deck.get(k) for k in END_KEYS}


def compare_base_decks(old: _deck.Deck, new: _deck.Deck) -> bool:
    """True when ``new`` extends ``old``; False when identical. Raises otherwise.

    Only ``max_step`` / ``stop_time`` may differ, only upward, and a key may
    not appear or disappear.
    """
    keys = set(old) | set(new)
    diff = sorted(k for k in keys if old.get(k, _MISSING) != new.get(k, _MISSING))
    if not diff:
        return False
    other = [k for k in diff if k not in END_KEYS]
    if other:
        shown = ", ".join(f"{k}: {old.get(k, '<absent>')!r} -> {new.get(k, '<absent>')!r}" for k in other[:12])
        raise ValueError(
            "The deck differs from the one this run directory was started with; restart mode only allows "
            f"max_step / stop_time to increase. Differences: {shown}"
        )
    for k in diff:
        if k not in old or k not in new:
            raise ValueError(f"{k} was added or removed between segments; only increases are allowed")
        if not (_is_number(new[k]) and _is_number(old[k]) and float(new[k]) > float(old[k])):
            raise ValueError(f"{k} changed {old[k]!r} -> {new[k]!r}; only increases (run extensions) are allowed")
    return True


_MISSING = object()


# ---------------------------------------------------------------------------
# state file and lock


def _now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def load_state(run_dir: Path) -> dict | None:
    p = Path(run_dir) / STATE_FILE
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def save_state(run_dir: Path, state: dict) -> None:
    _write_json_atomic(Path(run_dir) / STATE_FILE, state)


def _job_identity() -> dict:
    return {
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "restart_count": int(os.environ.get("SLURM_RESTART_COUNT", "0") or 0),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "time": _now_iso(),
    }


def _pid_alive(pid: Any) -> bool:
    """False only for a pid that is definitely gone; an invalid pid counts as alive (never judged stale)."""
    if not isinstance(pid, int) or pid <= 0:
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# Seconds to wait between squeue attempts after a failure other than "Invalid job id" (slow controller).
SQUEUE_RETRY_DELAYS = (5.0, 15.0)


def _squeue(args: list[str]) -> subprocess.CompletedProcess | None:
    """Run ``squeue <args>``, retrying after a failure other than "Invalid job id". Returns the last result,
    or None when squeue is not installed or every attempt raised (e.g. timed out)."""
    if shutil.which("squeue") is None:
        return None
    result = None
    for delay in (0.0, *SQUEUE_RETRY_DELAYS):
        if delay:
            time.sleep(delay)
        try:
            result = subprocess.run(["squeue", *args], capture_output=True, text=True, timeout=60)
        except Exception:
            result = None
            continue
        if result.returncode == 0 or "invalid job id" in (result.stderr or "").lower():
            return result
    return result


def _slurm_job_active(job_id: str) -> bool | None:
    """True/False from squeue; None when squeue is unavailable or fails.

    Only a clear answer counts: squeue exiting 0 without the job, or "Invalid job id" (the job has left the
    queue). Any other failure (controller timeout, socket error) is unknown, never "inactive".
    """
    r = _squeue(["-h", "-j", str(job_id), "-o", "%T"])
    if r is None:
        return None
    if r.returncode != 0:
        return False if "invalid job id" in (r.stderr or "").lower() else None
    return r.stdout.strip() in {"RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "RESIZING", "STAGE_OUT"}


def _lock_is_stale(holder: dict, me: dict) -> bool:
    same_host = holder.get("host") == me["host"]
    hjob = holder.get("job_id")
    if hjob and hjob == me["job_id"]:
        # Same Slurm job: a requeued incarnation has a higher restart count.
        if int(holder.get("restart_count", 0)) < me["restart_count"]:
            return True
        return same_host and not _pid_alive(holder.get("pid", -1))
    if hjob:
        active = _slurm_job_active(hjob)
        if active is not None:
            return not active
    return same_host and not _pid_alive(holder.get("pid", -1))


# ---- numbered exclusive lock -------------------------------------------------
# A lock is a directory of numbered files. Each acquisition creates the next number ``<n>`` (holder identity as
# JSON) by an exclusive hard link of a fully written temporary file; the lock is held by the highest number,
# and is free when that number has a ``<n>.released`` marker. No file is ever removed or renamed, so creating
# ``<n+1>`` succeeds for exactly one contender, and only while ``<n>`` is the highest: taking over a stale
# holder never leaves a moment in which the lock looks free (a rename-aside or unlink would), and a contender
# with an out-of-date view simply fails to create its number and looks again. A directory listing that misses
# a just-created entry is harmless for the same reason. Each acquisition adds at most two small files.


def _lock_head(lock_dir: Path) -> int | None:
    try:
        nums = [int(e.name) for e in lock_dir.iterdir() if e.name.isdigit()]
    except FileNotFoundError:
        return None
    return max(nums) if nums else None


def lock_holder(lock_dir: Path) -> tuple[int, dict] | None:
    """``(number, holder identity)`` of the live holder, or None when the lock is free."""
    lock_dir = Path(lock_dir)
    head = _lock_head(lock_dir)
    if head is None or (lock_dir / f"{head}.released").exists():
        return None
    try:
        return head, json.loads((lock_dir / str(head)).read_text())
    except FileNotFoundError:
        return None
    except ValueError:
        return head, {}


def numbered_lock_acquire(lock_dir: Path, me: dict, is_stale, tries: int = 50) -> tuple[int | None, dict | None]:
    """Try to take the lock in ``lock_dir``: ``(n, None)`` when acquired as number ``n``, ``(None, holder)``
    when a live holder has it. ``is_stale(holder)`` decides whether a holder that never released is gone."""
    lock_dir = Path(lock_dir)
    lock_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(me)
    for _ in range(tries):
        head = _lock_head(lock_dir)
        if head is not None and not (lock_dir / f"{head}.released").exists():
            try:
                holder = json.loads((lock_dir / str(head)).read_text())
            except FileNotFoundError:
                continue
            except ValueError:
                holder = {}
            if not is_stale(holder):
                return None, holder
        # The number after the one just judged free or stale, never a fresh reading: if another contender has
        # created head + 1 meanwhile, the link below fails and the new holder is judged on the next pass.
        n = (head or 0) + 1
        tmp = lock_dir / f".tmp.{socket.gethostname()}.{os.getpid()}.{time.time_ns()}"
        tmp.write_text(payload)
        try:
            os.link(tmp, lock_dir / str(n))
        except FileExistsError:
            continue  # another contender created n first (or our view was out of date): look again
        finally:
            tmp.unlink(missing_ok=True)
        return n, None
    raise RuntimeError(f"could not acquire the lock in {lock_dir} after {tries} attempts")


def numbered_lock_release(lock_dir: Path, n: int) -> None:
    """Mark number ``n`` released (only its holder calls this)."""
    marker = Path(lock_dir) / f"{n}.released"
    with contextlib.suppress(FileExistsError):
        marker.write_text(json.dumps({"released": _now_iso(), "pid": os.getpid()}))


_HELD_LOCKS: dict[Path, tuple[int, int]] = {}  # run dir -> (lock number, owning thread id)


def _lock_key(run_dir: Path) -> Path:
    return Path(run_dir).resolve()


def acquire_lock(run_dir: Path) -> bool:
    """Exclusive per-run-directory lock (``<run_dir>/.adept_restart.lock/``, see above). A stale holder — its
    Slurm job is gone, an earlier incarnation of this requeued job, or a dead process on this host — is
    superseded; a live holder, or one whose state is unknown, raises.

    Returns True when this call took the lock, False when this process already holds it (``run_resumable``
    takes it before ergoExo starts; the segment then finds it held). Only the caller that got True releases.
    """
    held = _HELD_LOCKS.get(_lock_key(run_dir))
    if held is not None:
        if held[1] == threading.get_ident():
            return False
        raise RuntimeError(f"Run directory {run_dir} is locked by another thread of this process")
    lock_dir = Path(run_dir) / LOCK_DIR
    me = _job_identity()
    n, holder = numbered_lock_acquire(lock_dir, me, lambda h: _lock_is_stale(h, me))
    if n is None:
        raise RuntimeError(_locked_message(run_dir, holder))
    _HELD_LOCKS[_lock_key(run_dir)] = (n, threading.get_ident())
    return True


def _locked_message(run_dir: Path, holder: dict | None) -> str:
    lock_dir = Path(run_dir) / LOCK_DIR
    head = _lock_head(lock_dir)
    return (
        f"Run directory {run_dir} is locked by {holder} (still running, or its state is unknown). If that "
        f"holder is really gone, mark it released: touch {lock_dir / f'{head}.released'}"
    )


def release_lock(run_dir: Path) -> None:
    """Release the lock if this process holds it (safe to call more than once)."""
    held = _HELD_LOCKS.pop(_lock_key(run_dir), None)
    if held is not None:
        numbered_lock_release(Path(run_dir) / LOCK_DIR, held[0])


@atexit.register
def _release_held_locks() -> None:
    for run_dir in list(_HELD_LOCKS):
        release_lock(run_dir)


# ---------------------------------------------------------------------------
# checkpoints


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    step: int


@dataclass(frozen=True)
class CheckpointHeader:
    nlevels: int
    istep: int
    t_new: float
    dt: float


def read_checkpoint_header(path: Path) -> CheckpointHeader:
    """Parse ``WarpXHeader``: title, nlevels, istep, nsubsteps, t_new, t_old, dt
    (``FlushFormatPlotfile::WriteWarpXHeader`` at WarpX 72280884a)."""
    lines = (Path(path) / "WarpXHeader").read_text().splitlines()
    if len(lines) < 7 or not lines[0].startswith("Checkpoint version"):
        raise ValueError(f"{path}/WarpXHeader is truncated or not a WarpX checkpoint header")
    return CheckpointHeader(
        nlevels=int(lines[1].split()[0]),
        istep=int(lines[2].split()[0]),
        t_new=float(lines[4].split()[0]),
        dt=float(lines[6].split()[0]),
    )


def list_checkpoints(run_dir: Path, chk_prefix: str) -> list[Checkpoint]:
    """Checkpoint directories ``<prefix><digits>``, oldest first (excludes
    ``*.incomplete`` and AMReX's ``*.old.*`` renames)."""
    prefix = Path(run_dir) / chk_prefix
    if not prefix.parent.is_dir():
        return []
    rx = re.compile(rf"^{re.escape(prefix.name)}(\d+)$")
    out = []
    for e in prefix.parent.iterdir():
        m = rx.match(e.name)
        if m and e.is_dir():
            out.append(Checkpoint(e, int(m.group(1))))
    return sorted(out, key=lambda c: c.step)


def checkpoint_payload_complete(chk: Checkpoint) -> bool:
    """Header parses and every level's ``DM`` file exists. WarpX writes the
    DistributionMapping files after all field MultiFabs and particles
    (``FlushFormatCheckpoint::WriteToFile``)."""
    try:
        hdr = read_checkpoint_header(chk.path)
    except Exception:
        return False
    if hdr.istep != chk.step:
        return False
    return all((chk.path / f"Level_{lev}" / "DM").is_file() for lev in range(hdr.nlevels))


def max_step_printed(text: str) -> int:
    best = -1
    for m in _STEP_ENDS_RE.finditer(text):
        best = max(best, int(m.group(1)))
    return best


def is_trusted(
    chk: Checkpoint, newer: list[Checkpoint], *, exited_cleanly: bool, step_printed: int, trusted: set[int]
) -> bool:
    """Complete payload plus evidence that WarpX finished the write."""
    if not checkpoint_payload_complete(chk):
        return False
    if chk.step in trusted or exited_cleanly or step_printed > chk.step:
        return True
    # WarpX writes checkpoints one after another, so starting a newer one
    # means this one was finished.
    return any((c.path / "WarpXHeader").is_file() for c in newer)


def classify_checkpoints(
    run_dir: Path, chk_prefix: str, *, exited_cleanly: bool, step_printed: int, trusted: set[int]
) -> tuple[list[Checkpoint], list[Checkpoint]]:
    """``(trusted, untrusted)``, both oldest first."""
    chks = list_checkpoints(run_dir, chk_prefix)
    good, bad = [], []
    for i, c in enumerate(chks):
        ok = is_trusted(c, chks[i + 1 :], exited_cleanly=exited_cleanly, step_printed=step_printed, trusted=trusted)
        (good if ok else bad).append(c)
    return good, bad


def quarantine_incomplete(path: Path) -> Path:
    """Rename an untrusted checkpoint out of the way (``<name>.incomplete``, made unique if a checkpoint of
    the same step was quarantined before) and return the new path."""
    dst = path.with_name(path.name + ".incomplete")
    if dst.exists():
        dst = path.with_name(f"{path.name}.incomplete.{time.time_ns()}")
    os.replace(path, dst)
    return dst


def prune_checkpoints(run_dir: Path, chk_prefix: str, trusted: list[Checkpoint]) -> list[str]:
    """Delete every trusted checkpoint but the newest, and AMReX ``*.old.*``
    renames of checkpoint directories. Returns the removed paths."""
    removed = []
    for c in trusted[:-1]:
        shutil.rmtree(c.path, ignore_errors=True)
        removed.append(str(c.path))
    prefix = Path(run_dir) / chk_prefix
    if prefix.parent.is_dir() and trusted:
        rx = re.compile(rf"^{re.escape(prefix.name)}\d+\.old\.")
        for e in prefix.parent.iterdir():
            if rx.match(e.name) and e.is_dir():
                shutil.rmtree(e, ignore_errors=True)
                removed.append(str(e))
    return removed


# ---------------------------------------------------------------------------
# rewinding outputs to a checkpoint step


def _all_diag_prefixes(deck: _deck.Deck) -> list[str]:
    """``file_prefix`` of every full-type diagnostic, checkpoints included."""
    names = [str(x) for x in _as_list(deck.get("diagnostics.diags_names"))]
    return [str(deck.get(f"{n}.file_prefix") or f"diags/{n}") for n in names]


def _prefix_owner(entry: Path, prefixes: list[Path]) -> Path | None:
    """The configured prefix an entry belongs to: its own directory (exact name) or ``<prefix><digits>``,
    the longest match winning (``diag12000005`` is diag12's step 5, not diag1's step 2000005)."""
    best = None
    for pfx in prefixes:
        if pfx.parent != entry.parent:
            continue
        rest = entry.name[len(pfx.name) :] if entry.name.startswith(pfx.name) else None
        if rest is not None and (rest == "" or rest.isdigit()) and (best is None or len(pfx.name) > len(best.name)):
            best = pfx
    return best


def _full_diags(deck: _deck.Deck) -> list[tuple[str, str, str]]:
    """``(name, format, file_prefix)`` of every non-checkpoint full-type diagnostic."""
    out = []
    for n in [str(x) for x in _as_list(deck.get("diagnostics.diags_names"))]:
        fmt = str(deck.get(f"{n}.format") or "plotfile").lower()
        if fmt == "checkpoint":
            continue
        out.append((n, fmt, str(deck.get(f"{n}.file_prefix") or f"diags/{n}")))
    return out


def _reduced_outputs(deck: _deck.Deck, run_dir: Path) -> list[tuple[Path, Path]]:
    default_path = str(deck.get("reduced_diags.path") or "diags/reducedfiles")
    default_ext = str(deck.get("reduced_diags.extension") or "txt")
    out = []
    for name in [str(x) for x in _as_list(deck.get("warpx.reduced_diags_names"))]:
        base = run_dir / str(deck.get(f"{name}.path") or default_path)
        ext = str(deck.get(f"{name}.extension") or default_ext)
        out.append((base / f"{name}.{ext}", base / name))
    return out


def _move_aside(src: Path, run_dir: Path, dest_root: Path) -> None:
    dst = dest_root / src.relative_to(run_dir)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst = dst.with_name(f"{dst.name}.{int(time.time())}")
    os.replace(src, dst)


def truncate_table(path: Path, step: int, removed_to: Path | None = None) -> int:
    """Keep header lines and complete rows with ``step_column <= step``.
    Returns the number of rows removed (they are appended to ``removed_to``)."""
    text = path.read_text(errors="replace")
    keep, removed = [], []
    for ln in text.splitlines(keepends=True):
        if not ln.endswith("\n"):
            removed.append(ln + "\n")  # partial last row of a killed writer
            continue
        s = ln.strip()
        if not s:
            continue
        tok = s.split()[0]
        if s.startswith("#") or tok.startswith("["):
            keep.append(ln)
            continue
        try:
            row_step = int(float(tok))
        except ValueError:
            removed.append(ln)
            continue
        (keep if row_step <= step else removed).append(ln)
    if removed:
        tmp = path.with_name(f".{path.name}.rewind.tmp")
        tmp.write_text("".join(keep))
        os.replace(tmp, path)
        if removed_to is not None:
            removed_to.parent.mkdir(parents=True, exist_ok=True)
            with removed_to.open("a") as fh:
                fh.writelines(removed)
    return len(removed)


def rewind_outputs(run_dir: Path, deck: _deck.Deck, step: int, dest_root: Path) -> dict[str, int]:
    """Move outputs written after ``step`` into ``dest_root`` (same relative
    layout) and truncate reduced tables to rows ``<= step``. All WarpX outputs
    are labelled with the step count after the step that wrote them, so
    ``label > step`` is exactly what a restart from checkpoint ``step`` replays.
    ``step = -1`` clears everything (a fresh start)."""
    run_dir = Path(run_dir)
    moved = rows = 0
    prefixes = [run_dir / p for p in _all_diag_prefixes(deck)]
    for _name, fmt, prefix_s in _full_diags(deck):
        prefix = run_dir / prefix_s
        if prefix.is_dir():
            # An openPMD series directory; a BoundaryScraping diagnostic instead writes one series per
            # boundary inside it (<prefix>/particles_at_<edge>/openpmd_<step>.h5, WarpX
            # BoundaryScrapingDiagnostics), which must be rewound the same way.
            series = [prefix, *(d for d in sorted(prefix.glob("particles_at_*")) if d.is_dir())]
            for sdir in series:
                for e in sorted(sdir.iterdir()):
                    m = _OPENPMD_ITER_RE.match(e.name)
                    if m and int(m.group(1)) > step:
                        _move_aside(e, run_dir, dest_root)
                        moved += 1
        if fmt == "plotfile" and prefix.parent.is_dir():
            for e in sorted(prefix.parent.iterdir()):
                if _prefix_owner(e, prefixes) != prefix or e.name == prefix.name:
                    continue  # another diagnostic's (or a checkpoint's) entry, or this diag's own directory
                if int(e.name[len(prefix.name) :]) > step:
                    _move_aside(e, run_dir, dest_root)
                    moved += 1
    for table, h5dir in _reduced_outputs(deck, run_dir):
        if table.is_file():
            rows += truncate_table(table, step, dest_root / table.relative_to(run_dir).with_suffix(".removed-rows"))
        if h5dir.is_dir():
            for e in sorted(h5dir.iterdir()):
                m = _OPENPMD_ITER_RE.match(e.name)
                if m and int(m.group(1)) > step:
                    _move_aside(e, run_dir, dest_root)
                    moved += 1
    return {"moved": moved, "rows_removed": rows}


# ---------------------------------------------------------------------------
# job timing and the in-run monitor


def _parse_slurm_time(s: str) -> float | None:
    s = s.strip()
    if not s or s in ("N/A", "Unknown", "NONE"):
        return None
    try:
        return _dt.datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def _env_epoch(name: str) -> float | None:
    try:
        v = float(os.environ.get(name, ""))
    except ValueError:
        return None
    return v if v > 0 else None


def _slurm_job_fields() -> tuple[float | None, float | None, str | None, str | None]:
    """``(start, end, start_source, end_source)``; each source is "squeue", "env" or None. See slurm_job_times."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None, None, None, None
    start = end = None
    r = _squeue(["-h", "-j", job, "-o", "%S|%e"])
    if r is not None and r.returncode == 0 and "|" in r.stdout:
        s, e = r.stdout.strip().split("|", 1)
        start, end = _parse_slurm_time(s), _parse_slurm_time(e)
    start_src = "squeue" if start is not None else None
    end_src = "squeue" if end is not None else None
    if start is None and (v := _env_epoch("SLURM_JOB_START_TIME")) is not None:
        start, start_src = v, "env"
    if end is None and (v := _env_epoch("SLURM_JOB_END_TIME")) is not None:
        end, end_src = v, "env"
    return start, end, start_src, end_src


def _times_source(start_src: str | None, end_src: str | None) -> str:
    srcs = {x for x in (start_src, end_src) if x}
    return "+".join(x for x in ("squeue", "env") if x in srcs) or "none"


def slurm_job_times() -> tuple[float | None, float | None, str]:
    """``(start, end, source)`` of the current Slurm job, in epoch seconds.

    squeue is preferred (it follows later time-limit changes); a field squeue does not give (it failed after
    its retries, or printed a time this parser cannot read, e.g. under ``SLURM_TIME_FORMAT=relative``) comes
    from Slurm's ``SLURM_JOB_START_TIME`` / ``SLURM_JOB_END_TIME`` (set when the job starts). ``source`` is
    ``"squeue"``, ``"env"``, ``"squeue+env"`` (fields from both), or ``"none"`` outside Slurm or when neither
    gives anything.
    """
    start, end, start_src, end_src = _slurm_job_fields()
    return start, end, _times_source(start_src, end_src)


def stop_file_active(path: Path | None, since: float) -> bool:
    """A stop file counts only if it was written at or after ``since`` (the job's start, else the segment's,
    less a few seconds of clock skew): a file left by an earlier job or a fixed path never stops a new one."""
    if path is None:
        return False
    try:
        return path.stat().st_mtime >= since
    except FileNotFoundError:
        return False


def checkpoint_times(job_start: float, first_after: float | None, every: float | None, until: float) -> list[float]:
    """Absolute times (epoch s) of the scheduled checkpoints within ``until``."""
    if first_after is None and every is None:
        return []
    t = job_start + 60.0 * (first_after if first_after is not None else every)
    out = []
    while t < until and len(out) < 100000:
        out.append(t)
        if not every:
            break
        t += 60.0 * every
    return out


@dataclass
class SegmentMonitor:
    """Runs beside WarpX: sends the scheduled checkpoint signal, the stop
    signal on the stop file / job end, and prunes old checkpoints.

    Signals are held until WarpX has installed its handlers: before that
    ``SIGUSR1/2`` would kill it. WarpX installs them in its constructor, before
    ``InitData`` prints "restart from checkpoint" (restarts) and before the
    first ``STEP`` line (fresh starts), so either line means ready.
    """

    run_dir: Path
    chk_prefix: str
    schedule: list[float]
    stop_at: float | None
    stop_file: Path | None
    trusted_steps: set[int]
    stop_since: float = 0.0
    poll: float = 2.0
    prune_every: float = 15.0
    min_gap_before_stop: float = 120.0
    # results
    stop_reason: str | None = None
    signals_sent: list[tuple[str, str]] = field(default_factory=list)
    pruned: list[str] = field(default_factory=list)
    step_printed: int = -1

    def __post_init__(self) -> None:
        self._ready = threading.Event()
        self._done = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._next = 0

    # runner hooks ------------------------------------------------------
    def on_stdout_line(self, line: str) -> None:
        if line.startswith("STEP "):
            self._ready.set()
            m = _STEP_ENDS_RE.match(line)
            if m:
                self.step_printed = max(self.step_printed, int(m.group(1)))
        elif "restart from checkpoint" in line:
            self._ready.set()

    def start(self, proc: subprocess.Popen) -> None:
        self._proc = proc
        self._thread = threading.Thread(target=self._loop, name="warpx-restart-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=30)

    # internals ---------------------------------------------------------
    def _send(self, sig: signal.Signals, why: str) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        try:
            self._proc.send_signal(sig)
            self.signals_sent.append((sig.name, why))
            print(f"[restart] sent {sig.name} to WarpX ({why})", flush=True)
        except ProcessLookupError:
            pass

    def _stop_requested(self, now: float) -> str | None:
        if stop_file_active(self.stop_file, self.stop_since):
            return "stop_file"
        if self.stop_at is not None and now >= self.stop_at:
            return "walltime"
        return None

    def _prune(self) -> None:
        try:
            good, _bad = classify_checkpoints(
                self.run_dir,
                self.chk_prefix,
                exited_cleanly=False,
                step_printed=self.step_printed,
                trusted=self.trusted_steps,
            )
            self.trusted_steps.update(c.step for c in good)
            self.pruned.extend(prune_checkpoints(self.run_dir, self.chk_prefix, good))
        except Exception as e:  # never let housekeeping kill the run
            print(f"[restart] checkpoint pruning skipped: {e}", flush=True)

    def _loop(self) -> None:
        last_prune = time.time()
        while not self._done.wait(self.poll):
            now = time.time()
            if self.stop_reason is None:
                reason = self._stop_requested(now)
                if reason is not None and self._ready.is_set():
                    self.stop_reason = reason
                    self._send(STOP_SIGNAL, reason)
            if self.stop_reason is None and self._ready.is_set():
                due = False
                while self._next < len(self.schedule) and self.schedule[self._next] <= now:
                    self._next += 1
                    due = True
                # One checkpoint for any number of overdue times (e.g. several fell due while WarpX started up).
                if due and (self.stop_at is None or self.stop_at - now > self.min_gap_before_stop):
                    self._send(CHECKPOINT_SIGNAL, "schedule")
            if now - last_prune >= self.prune_every:
                last_prune = now
                self._prune()


# ---------------------------------------------------------------------------
# one simulation's restart context (used by BaseWarpX)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class RestartContext:
    """Per-module restart state, built in ``BaseWarpX.__init__``."""

    cfg: dict
    rcfg: RestartConfig
    run_dir: Path
    base_deck: _deck.Deck
    prepared: PreparedDeck
    leg: int  # 1-based run-extension index
    extending: bool
    manifest: dict

    @classmethod
    def build(cls, cfg: dict, rcfg: RestartConfig, base_deck: _deck.Deck, manifest: dict) -> RestartContext:
        run_dir = resolve_run_dir(cfg, rcfg)
        prepared = prepare_deck(base_deck)
        state = load_state(run_dir)
        leg, extending = 1, False
        if state is not None:
            ml = cfg.get("mlflow") or {}
            if state.get("experiment") != ml.get("experiment"):
                raise ValueError(
                    f"{run_dir} belongs to experiment {state.get('experiment')!r}, not {ml.get('experiment')!r}"
                )
            old_base = _deck.parse_deck_file(run_dir / BASE_DECK_FILE)
            extending = compare_base_decks(old_base, normalize_deck(base_deck))
            legs = state.get("legs") or [deck_end(old_base)]
            leg = len(legs) + (1 if extending else 0)
        return cls(cfg, rcfg, run_dir, base_deck, prepared, leg, extending, manifest)

    # -- MLflow param naming ---------------------------------------------
    def indexed(self, key: str) -> str:
        return f"{key}_{self.leg}"

    # -- the segment -----------------------------------------------------
    def run_segment(self, launch) -> dict:
        """Run (or skip to post-processing) one segment.

        ``launch(extra_args, monitor, log_banner)`` runs WarpX in the run
        directory and returns the runner's result dict.
        """
        from adept import patched_mlflow as mlflow

        run_dir = self.run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        self._owns_lock = acquire_lock(run_dir)
        try:
            return self._run_segment_locked(launch, mlflow)
        except BaseException:
            if self._owns_lock:
                release_lock(run_dir)
            raise

    def _run_segment_locked(self, launch, mlflow) -> dict:
        run_dir, rcfg = self.run_dir, self.rcfg
        active = mlflow.active_run()
        active_id = active.info.run_id if active is not None else None
        state = load_state(run_dir)
        if state is None:
            state = {
                "version": 1,
                "experiment": (self.cfg.get("mlflow") or {}).get("experiment"),
                "run_name": (self.cfg.get("mlflow") or {}).get("run"),
                "mlflow_run_id": active_id,
                "status": "new",
                "legs": [deck_end(self.base_deck)],
                "trusted_checkpoints": [],
                "segments": [],
                "created": _now_iso(),
            }
            (run_dir / BASE_DECK_FILE).write_text(_deck.render_deck(self.base_deck))
        elif state.get("mlflow_run_id") and active_id and state["mlflow_run_id"] != active_id:
            raise RuntimeError(
                f"{run_dir} belongs to MLflow run {state['mlflow_run_id']}, but this process is logging to "
                f"{active_id}. Resume with adept.warpx.restart.run_resumable (or "
                f"ergoExo(mlflow_run_id={state['mlflow_run_id']!r})) instead of starting a new MLflow run."
            )
        elif not state.get("mlflow_run_id"):
            state["mlflow_run_id"] = active_id

        if self.extending:
            state["legs"].append(deck_end(self.base_deck))
            (run_dir / BASE_DECK_FILE).write_text(_deck.render_deck(self.base_deck))
            state["status"] = "checkpointed"
            print(f"[restart] extending the run: leg {len(state['legs'])}, end {deck_end(self.base_deck)}")
        elif state.get("status") == "complete":
            raise RuntimeError(
                f"{run_dir} is already complete (MLflow run {state.get('mlflow_run_id')}). Raise max_step/stop_time "
                "to extend it, or choose a new run name / warpx.restart.run_dir to start over."
            )

        (run_dir / "inputs").write_text(_deck.render_deck(self.prepared.deck))
        self._finish_unrecorded_segment(state)
        self._retry_uploads(state, mlflow)

        trusted = set(state.get("trusted_checkpoints", []))
        last = state["segments"][-1] if state["segments"] else None
        good, bad = classify_checkpoints(
            run_dir,
            self.prepared.chk_prefix,
            exited_cleanly=bool(last and last.get("exit_code") == 0),
            step_printed=self._segment_step_printed(last),
            trusted=trusted,
        )
        for c in bad:
            dst = quarantine_incomplete(c.path)
            print(f"[restart] {c.path.name}: incomplete checkpoint, renamed to {dst.name} (not used)")
        state["trusted_checkpoints"] = sorted(c.step for c in good)
        source = good[-1] if good else None
        # F2: a run that already made progress never silently starts over from step 0
        reached = [s["end_step"] for s in state["segments"] if s.get("end_step") is not None] + sorted(trusted)
        post_only = state.get("status") == "simulated" and not self.extending  # needs no checkpoint
        if source is None and reached and not post_only:
            save_state(run_dir, state)
            raise RuntimeError(
                f"{run_dir}: earlier segments reached step {max(reached)}, but no usable checkpoint is left under "
                f"{self.prepared.chk_prefix}<step> (deleted or purged?). Nothing was moved. Restore the checkpoint, or "
                "use a new run name / warpx.restart.run_dir to start the simulation over."
            )
        prune_checkpoints(run_dir, self.prepared.chk_prefix, good)

        if source is not None:
            hdr = read_checkpoint_header(source.path)
            if self._end_reached(hdr):
                state["status"] = "simulated"
                save_state(run_dir, state)
                print(f"[restart] {source.path.name} is at the end of the simulation; post-processing only")
                return self._result(state, None, hdr)
        if state.get("status") == "simulated" and not self.extending:
            save_state(run_dir, state)
            return self._result(state, None, None)

        # -- guards before spending the allocation ---------------------------
        job_start, job_end, start_src, end_src = _slurm_job_fields()
        seg_start = time.time()
        if end_src == "env" and job_end <= seg_start:
            # A running job cannot have ended: a stale environment value (the start time with it, if it came
            # from the environment too). A squeue end in the past is real (the job is in its kill grace
            # period) and leads to "not enough time left to start" below.
            print(f"[restart] WARNING: ignoring SLURM_JOB_END_TIME {job_end:.0f}: it is in the past", flush=True)
            job_end, end_src = None, None
            if start_src == "env":
                job_start, start_src = None, None
        times_source = _times_source(start_src, end_src)
        # Inside a Slurm job with no known end, no stop before the time limit is possible: checkpoints every
        # PREEMPT_EVERY_MIN from the segment's start are then the only protection (see below).
        end_unknown = bool(os.environ.get("SLURM_JOB_ID")) and job_end is None
        stop_at = None
        if job_end is not None:
            stop_at = job_end - 60.0 * rcfg.stop_before_end
        if rcfg.stop_after is not None:
            t = seg_start + 60.0 * rcfg.stop_after
            stop_at = t if stop_at is None else min(stop_at, t)
        stop_file = rcfg.stop_file or os.environ.get(STOP_FILE_ENV)
        stop_path = Path(stop_file) if stop_file else None
        stop_since = (job_start if job_start is not None else seg_start) - STOP_FILE_SKEW_S
        if stop_file_active(stop_path, stop_since):
            save_state(run_dir, state)
            raise WarpxCheckpointed(run_dir, source.step if source else None, "stop requested before start")
        if stop_path is not None and stop_path.exists():
            print(f"[restart] ignoring stop file {stop_path}: written before this job started")
        if stop_at is not None and stop_at - seg_start < 60.0 * rcfg.min_start_minutes:
            save_state(run_dir, state)
            raise WarpxCheckpointed(run_dir, source.step if source else None, "not enough time left to start")
        if len(state["segments"]) >= rcfg.max_segments:
            raise RuntimeError(f"{run_dir}: max_segments = {rcfg.max_segments} reached without finishing")

        # -- rewind and launch -----------------------------------------------
        k = len(state["segments"]) + 1
        restart_step = source.step if source is not None else -1
        rew = rewind_outputs(run_dir, self.prepared.deck, restart_step, run_dir / REWOUND_DIR / f"segment-{k:03d}")
        if rew["moved"] or rew["rows_removed"]:
            print(f"[restart] rewound outputs to step {restart_step}: {rew}")
        first_after, every = rcfg.schedule_minutes(os.environ.get("SLURM_JOB_QOS"))
        anchor = job_start or seg_start
        if end_unknown:
            # Counted from the segment's start (a job shorter than the usual first checkpoint is covered too),
            # at most PREEMPT_EVERY_MIN apart, whatever the manifest or QOS asked for.
            every = PREEMPT_EVERY_MIN if every is None else min(every, PREEMPT_EVERY_MIN)
            first_after, anchor = every, seg_start
            print(
                "[restart] WARNING: this job's end time could not be read (squeue or SLURM_JOB_END_TIME), so WarpX "
                f"cannot be stopped before the time limit; writing a checkpoint every {every:g} min from now instead",
                flush=True,
            )
        # Job-relative times already past are dropped: a segment starting late in a job takes the next one.
        schedule = [t for t in checkpoint_times(anchor, first_after, every, stop_at or float("inf")) if t > seg_start]
        log = run_dir / "stdout.log"
        seg = {
            "index": k,
            "leg": len(state["legs"]),
            **{f"slurm_{kk}": vv for kk, vv in _job_identity().items()},
            "qos": os.environ.get("SLURM_JOB_QOS"),
            "job_times_source": times_source,
            "job_end_unknown": end_unknown,
            "started": _now_iso(),
            "restart_from": str(source.path.relative_to(run_dir)) if source else None,
            "restart_step": source.step if source else None,
            "random_seed": (
                segment_seed(self.prepared.deck.get("warpx.random_seed"), k) if source is not None else None
            ),
            "stop_at": _dt.datetime.fromtimestamp(stop_at).astimezone().isoformat() if stop_at else None,
            "checkpoint_schedule": [_dt.datetime.fromtimestamp(t).astimezone().isoformat() for t in schedule[:50]],
            "rewound": rew,
            "log_offset": log.stat().st_size if log.is_file() else 0,
            "uploaded_start": False,
            "uploaded_end": False,
        }
        state["segments"].append(seg)
        state["status"] = "running"
        save_state(run_dir, state)
        self._write_segment_files(seg, end=False)
        self._upload_segment(state, seg, mlflow, end=False)

        monitor = SegmentMonitor(
            run_dir=run_dir,
            chk_prefix=self.prepared.chk_prefix,
            schedule=schedule,
            stop_at=stop_at,
            stop_file=stop_path,
            stop_since=stop_since,
            trusted_steps=set(state["trusted_checkpoints"]),
            poll=float(os.environ.get(POLL_ENV, 2.0)),
            prune_every=7.5 * float(os.environ.get(POLL_ENV, 2.0)),
        )
        extra_args = [f"amr.restart={source.path.relative_to(run_dir)}"] if source is not None else []
        if seg["random_seed"] is not None:
            extra_args.append(f"warpx.random_seed={seg['random_seed']}")
        banner = (
            f"##### adept-warpx segment {k} job={seg['slurm_job_id']} restart_count={seg['slurm_restart_count']} "
            f"restart_from={seg['restart_from']} started={seg['started']}"
        )
        result = launch(extra_args, monitor, banner)
        return self._finish_segment(state, seg, result, monitor, mlflow)

    def _finish_segment(self, state: dict, seg: dict, result: dict, monitor: SegmentMonitor, mlflow) -> dict:
        run_dir = self.run_dir
        rc = int(result["exit_code"])
        good, bad = classify_checkpoints(
            run_dir,
            self.prepared.chk_prefix,
            exited_cleanly=(rc == 0),
            step_printed=monitor.step_printed,
            trusted=set(monitor.trusted_steps),
        )
        state["trusted_checkpoints"] = sorted(c.step for c in good)
        newest = good[-1] if good else None
        hdr = read_checkpoint_header(newest.path) if newest is not None else None
        progressed = newest is not None and (seg["restart_step"] is None or newest.step > seg["restart_step"])
        end_reached = hdr is not None and self._end_reached(hdr)
        # A stop: our own signal, or Slurm's SIGTERM / SIGKILL (directly, or as 128+sig from srun). Any other
        # signal death (SIGSEGV, SIGBUS, SIGFPE, ...) is a crash.
        stop_seen = monitor.stop_reason is not None or rc in KILL_EXIT_CODES
        seg.update(
            {
                "ended": _now_iso(),
                "exit_code": rc,
                "wall_time": float(result["wall_time"]),
                "end_step": newest.step if newest else None,
                "step_printed": monitor.step_printed,
                "stop_reason": monitor.stop_reason,
                "signals_sent": monitor.signals_sent,
                "pruned": len(monitor.pruned),
                "untrusted_checkpoints": [c.path.name for c in bad],
            }
        )
        if end_reached:
            if rc != 0:
                print(f"[restart] WARNING: WarpX exited {rc} after writing its final checkpoint; treating as finished")
            seg["reason"] = "finished"
            state["status"] = "simulated"
        elif progressed and (rc == 0 or stop_seen):
            seg["reason"] = monitor.stop_reason or ("signal" if rc == 0 else f"killed ({rc})")
            state["status"] = "checkpointed"
        else:
            seg["reason"] = "failed"
            state["status"] = "failed" if not progressed else "checkpointed"
        prune_checkpoints(run_dir, self.prepared.chk_prefix, good)
        save_state(run_dir, state)
        self._write_segment_files(seg, end=True)
        self._upload_segment(state, seg, mlflow, end=True)
        self._log_segment_metrics(seg, mlflow)

        if state["status"] == "simulated":
            return self._result(state, result, hdr)
        # run_segment releases the lock when this raises
        if seg["reason"] == "failed":
            detail = "no new complete checkpoint" if not progressed else "a crash without a stop request"
            raise RuntimeError(
                f"WarpX exited with status {rc} in segment {seg['index']} ({detail}). Logs: {run_dir}/stdout.log, "
                f"stderr.log. The run directory is resumable: re-run the manifest after fixing the cause."
            )
        raise WarpxCheckpointed(run_dir, newest.step if newest else None, seg["reason"])

    # -- helpers ---------------------------------------------------------
    def _end_reached(self, hdr: CheckpointHeader) -> bool:
        end = deck_end(self.base_deck)
        if end["max_step"] is not None and hdr.istep >= int(end["max_step"]):
            return True
        return end["stop_time"] is not None and hdr.t_new >= float(end["stop_time"]) - 1.0e-3 * hdr.dt

    def _segment_step_printed(self, seg: dict | None) -> int:
        if not seg:
            return -1
        log = self.run_dir / "stdout.log"
        if not log.is_file():
            return -1
        with log.open("rb") as fh:
            fh.seek(int(seg.get("log_offset", 0)))
            return max_step_printed(fh.read().decode("utf-8", errors="replace"))

    def _finish_unrecorded_segment(self, state: dict) -> None:
        """A segment without an ``ended`` record was killed with its driver."""
        if state["segments"] and "ended" not in state["segments"][-1]:
            seg = state["segments"][-1]
            seg.update({"ended": None, "exit_code": None, "reason": "killed (driver did not finish)"})
            seg["step_printed"] = self._segment_step_printed(seg)
            self._write_segment_files(seg, end=True)

    def _segment_dir(self, seg: dict) -> Path:
        return self.run_dir / SEGMENTS_DIR / f"{int(seg['index']):03d}"

    def _write_segment_files(self, seg: dict, *, end: bool) -> None:
        import yaml

        d = self._segment_dir(seg)
        d.mkdir(parents=True, exist_ok=True)
        if not end:
            shutil.copy(self.run_dir / "inputs", d / "inputs")
            (d / "config.yaml").write_text(yaml.safe_dump(self.manifest, sort_keys=False))
        else:
            used = self.run_dir / str(self.prepared.deck.get("warpx.used_inputs_file") or "warpx_used_inputs")
            if used.is_file():
                shutil.copy(used, d / "warpx_used_inputs")
        _write_json_atomic(d / "job.json", seg)

    def _upload_segment(self, state: dict, seg: dict, mlflow, *, end: bool) -> None:
        key = "uploaded_end" if end else "uploaded_start"
        if mlflow.active_run() is None:
            return
        try:
            mlflow.log_artifacts(str(self._segment_dir(seg)), artifact_path=f"{SEGMENTS_DIR}/{int(seg['index']):03d}")
            seg[key] = True
        except Exception as e:
            print(f"[restart] WARNING: uploading segment {seg['index']} files failed ({e}); retrying next segment")
        save_state(self.run_dir, state)

    def _retry_uploads(self, state: dict, mlflow) -> None:
        for seg in state["segments"]:
            if not seg.get("uploaded_end") or not seg.get("uploaded_start"):
                self._upload_segment(state, seg, mlflow, end=True)
                if seg.get("uploaded_end"):
                    seg["uploaded_start"] = True
        save_state(self.run_dir, state)

    def _log_segment_metrics(self, seg: dict, mlflow) -> None:
        if mlflow.active_run() is None:
            return
        try:
            k = int(seg["index"])
            metrics = {"restart_segment_wall_time_s": float(seg.get("wall_time") or 0.0)}
            if seg.get("end_step") is not None:
                metrics["restart_segment_end_step"] = float(seg["end_step"])
            mlflow.log_metrics(metrics, step=k)
            mlflow.set_tags({"warpx.restart.run_dir": str(self.run_dir), "warpx.restart.segments": str(k)})
        except Exception as e:
            print(f"[restart] WARNING: segment metrics not logged: {e}")

    def _result(self, state: dict, result: dict | None, hdr: CheckpointHeader | None) -> dict:
        segs = state["segments"]
        wall_total = sum(float(s.get("wall_time") or 0.0) for s in segs)
        end = deck_end(self.base_deck)
        planned = None
        if end["max_step"] is not None:
            planned = int(end["max_step"])
        elif end["stop_time"] is not None and hdr is not None and hdr.dt > 0:
            planned = round(float(end["stop_time"]) / hdr.dt)
        out = (
            dict(result)
            if result is not None
            else {
                "run_dir": self.run_dir,
                "exit_code": segs[-1].get("exit_code", 0) if segs else 0,
                "crashed": False,
                "wall_time": 0.0,
                "cmd": [],
            }
        )
        out["restart"] = {
            "segments": len(segs),
            "wall_time_total": wall_total,
            "final_step": hdr.istep if hdr is not None else None,
            "planned_steps": planned,
            "leg": len(state["legs"]),
        }
        return out

    def mark_postprocessed(self) -> None:
        if getattr(self, "_owns_lock", False):  # else run_resumable holds it and releases it when done
            release_lock(self.run_dir)


# ---------------------------------------------------------------------------
# driver helper


@dataclass(frozen=True)
class ResumeResult:
    status: str  # "complete" | "checkpointed"
    mlflow_run_id: str
    exit_code: int
    run_dir: Path | None = None
    detail: str = ""


def restart_enabled(cfg: dict) -> bool:
    """True for a WarpX manifest whose ``warpx.restart`` block turns restart mode on (``{}`` included)."""
    return cfg.get("solver") == "warpx" and RestartConfig.from_warpx_cfg(cfg.get("warpx") or {}) is not None


def base_deck_from_cfg(cfg: dict) -> _deck.Deck:
    """The deck as configured: the deck file with ``warpx.overrides`` applied (what BaseWarpX builds)."""
    warpx_cfg = cfg.get("warpx") or {}
    deck = _deck.parse_deck_file(warpx_cfg["deck"])
    _deck.merge_overrides(deck, warpx_cfg.get("overrides") or {})
    return deck


def preflight(cfg: dict) -> None:
    """Checks that must fail before any MLflow run is reopened: the deck matches (or extends) the one the run
    directory was started with, and a completed run is only re-run as an extension. Raising later, inside
    ergoExo's MLflow context, would turn a FINISHED run into FAILED. (``run_resumable`` takes the run-directory
    lock before calling this, so a live holder is refused before MLflow too.)"""
    rcfg = RestartConfig.from_warpx_cfg(cfg.get("warpx") or {})
    if rcfg is None:
        return
    run_dir = resolve_run_dir(cfg, rcfg)
    state = load_state(run_dir)
    if state is None:
        return
    ml = cfg.get("mlflow") or {}
    if state.get("experiment") != ml.get("experiment"):
        raise ValueError(f"{run_dir} belongs to experiment {state.get('experiment')!r}, not {ml.get('experiment')!r}")
    base = base_deck_from_cfg(cfg)
    prepare_deck(base)
    extending = compare_base_decks(_deck.parse_deck_file(run_dir / BASE_DECK_FILE), normalize_deck(base))
    if state.get("status") == "complete" and not extending:
        raise RuntimeError(
            f"{run_dir} is already complete (MLflow run {state.get('mlflow_run_id')}). Raise max_step/stop_time "
            "to extend it, or choose a new run name / warpx.restart.run_dir to start over."
        )


def stored_mlflow_run_id(cfg: dict) -> str | None:
    """The MLflow run id recorded in the run directory, if this manifest has
    restart mode on and a previous segment ran."""
    rcfg = RestartConfig.from_warpx_cfg(cfg.get("warpx", {}))
    if rcfg is None:
        return None
    state = load_state(resolve_run_dir(cfg, rcfg))
    return None if state is None else state.get("mlflow_run_id")


def run_resumable(cfg: dict, adept_module=None, **exo_kwargs) -> ResumeResult:
    """Run one segment of a restartable WarpX simulation through ``ergoExo``.

    Resumes the MLflow run stored in the run directory (one MLflow run per
    simulation). Returns ``status="checkpointed"`` with
    ``exit_code=EXIT_CHECKPOINTED`` when the segment stopped at a checkpoint —
    the MLflow run is then marked KILLED and tagged
    ``warpx.restart.state=checkpointed`` — or ``status="complete"`` after
    post-processing. Errors propagate.
    """
    from adept import ergoExo
    from adept import patched_mlflow as mlflow

    rcfg = RestartConfig.from_warpx_cfg(cfg.get("warpx") or {})
    run_dir = resolve_run_dir(cfg, rcfg) if rcfg is not None else None
    if run_dir is not None:
        # Take the run-directory lock before any MLflow call: a second driver on a simulation that is still
        # running fails here, without reopening (and then failing) that simulation's MLflow run. The segment
        # inside ergoExo finds the lock already held by this process; the finally below releases it.
        run_dir.mkdir(parents=True, exist_ok=True)
        acquire_lock(run_dir)
    try:
        preflight(cfg)
        run_id = stored_mlflow_run_id(cfg)
        exo = ergoExo(mlflow_run_id=run_id, **exo_kwargs)
        modules = exo.setup(cfg=cfg, adept_module=adept_module)
        client = mlflow.tracking.MlflowClient()
        try:
            exo(modules)
        except WarpxCheckpointed as e:
            with contextlib.suppress(Exception):
                client.set_tag(exo.mlflow_run_id, "warpx.restart.state", "checkpointed")
                client.set_terminated(exo.mlflow_run_id, "KILLED")
            print(f"[restart] {e}")
            return ResumeResult("checkpointed", exo.mlflow_run_id, EXIT_CHECKPOINTED, e.run_dir, e.reason)
        if run_dir is not None:
            state = load_state(run_dir)
            if state is not None:
                state["status"] = "complete"
                state["completed"] = _now_iso()
                save_state(run_dir, state)
        with contextlib.suppress(Exception):
            client.set_tag(exo.mlflow_run_id, "warpx.restart.state", "complete")
        return ResumeResult("complete", exo.mlflow_run_id, 0, run_dir)
    finally:
        # Released here on every path, including a failure inside ergoExo between the solve and
        # post-processing (e.g. MLflow unreachable), rather than left for other hosts to judge stale.
        if run_dir is not None:
            release_lock(run_dir)


def iter_segments(run_dir: Path) -> Iterator[dict]:
    state = load_state(run_dir) or {}
    yield from state.get("segments", [])
