"""A stand-in for the WarpX binary, for the restart tests.

It reproduces the behaviour adept's restart logic depends on (checked against
WarpX 72280884a):

- ``inputs`` plus ``key=value`` command-line overrides (``amr.restart=...``);
- outputs labelled with ``istep`` (= loop step + 1): reduced-table rows
  ``<istep> <time> <value>`` appended on restart without a new header,
  openPMD dumps ``<prefix>/openpmd_%06d.h5`` on absolute cadences;
- signal handlers for ``warpx.break_signals`` (checkpoint via
  dump_last_timestep, then stop) and ``warpx.checkpoint_signals``
  (checkpoint and continue), installed only after a startup delay;
- checkpoint directories ``<prefix><istep>`` written header first,
  ``Level_0/DM`` last;
- ``STEP n starts`` / ``STEP n ends`` lines, "restart from checkpoint".

Test knobs (environment): FAKE_WARPX_STEP_SLEEP (s per step),
FAKE_WARPX_STARTUP (s before handlers are installed), FAKE_WARPX_CRASH_AT
(exit 3 after that istep), FAKE_WARPX_PARTIAL_CHK_AT (start a checkpoint at
that istep, then SIGKILL itself mid-write).
"""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

from adept.warpx import deck as _deck

DT = 1.0e-16


def _as_list(v):
    return [] if v is None else (v if isinstance(v, list) else [v])


def _signum(name: str) -> int:
    return getattr(signal, "SIG" + str(name).upper().removeprefix("SIG"))


def main(argv: list[str]) -> int:
    deck = _deck.parse_deck_file(argv[1])
    for arg in argv[2:]:
        k, v = arg.split("=", 1)
        deck[k] = v
    Path("warpx_used_inputs").write_text(_deck.render_deck(deck))

    max_step = int(deck.get("max_step", 10**9))
    stop_time = float(deck.get("stop_time", 1.0e9))
    names = [str(n) for n in _as_list(deck.get("diagnostics.diags_names"))]
    chk = next((n for n in names if str(deck.get(f"{n}.format")) == "checkpoint"), None)
    chk_prefix = str(deck.get(f"{chk}.file_prefix")) if chk else None
    chk_digits = int(deck.get(f"{chk}.file_min_digits", 6)) if chk else 6
    chk_every = int(deck.get(f"{chk}.intervals", 0)) if chk else 0
    fulls = [n for n in names if n != chk]
    reduced = [str(n) for n in _as_list(deck.get("warpx.reduced_diags_names"))]

    flags = {"break": False, "checkpoint": False}
    time.sleep(float(os.environ.get("FAKE_WARPX_STARTUP", "0")))
    for s in _as_list(deck.get("warpx.break_signals")):
        signal.signal(_signum(s), lambda *_: flags.__setitem__("break", True))
    for s in _as_list(deck.get("warpx.checkpoint_signals")):
        signal.signal(_signum(s), lambda *_: flags.__setitem__("checkpoint", True))

    istep = 0
    restart = deck.get("amr.restart")
    if restart:
        lines = (Path(restart) / "WarpXHeader").read_text().splitlines()
        istep = int(lines[2].split()[0])
        print(f"--- INFO    : restart from checkpoint {restart}", flush=True)
    else:
        for rd in reduced:
            p = Path("diags/reducedfiles") / f"{rd}.txt"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("#[0]step() [1]time(s) [2]value()\n")

    crash_at = int(os.environ.get("FAKE_WARPX_CRASH_AT", "-1"))
    partial_at = int(os.environ.get("FAKE_WARPX_PARTIAL_CHK_AT", "-1"))
    sleep = float(os.environ.get("FAKE_WARPX_STEP_SLEEP", "0.01"))

    def write_checkpoint(n: int, *, partial: bool = False) -> None:
        d = Path(f"{chk_prefix}{n:0{chk_digits}d}")
        d.mkdir(parents=True, exist_ok=True)
        t = n * DT
        (d / "WarpXHeader").write_text(f"Checkpoint version: 1\n1\n{n} \n1 \n{t!r} \n{t - DT!r} \n{DT!r} \n0\n1\n")
        if partial:
            os.kill(os.getpid(), signal.SIGKILL)
        (d / "Level_0").mkdir(exist_ok=True)
        (d / "Level_0" / "Ex_fp_D_00000").write_bytes(b"\0" * 64)
        (d / "Level_0" / "DM").write_text("1\n(1 0\n0\n)\n")
        print(f"--- INFO    : Writing checkpoint {d}", flush=True)

    while istep < max_step and istep * DT < stop_time:
        step = istep
        print(f"STEP {step + 1} starts ...", flush=True)
        time.sleep(sleep)
        istep = step + 1
        for rd in reduced:
            every = int(deck.get(f"{rd}.intervals", 1))
            if istep % every == 0:
                with (Path("diags/reducedfiles") / f"{rd}.txt").open("a") as fh:
                    fh.write(f"{istep} {istep * DT!r} {float(istep)!r}\n")
        for n in fulls:
            every = int(deck.get(f"{n}.intervals", 0))
            if every > 0 and istep % every == 0:
                d = Path(str(deck.get(f"{n}.file_prefix") or f"diags/{n}"))
                d.mkdir(parents=True, exist_ok=True)
                (d / f"openpmd_{istep:06d}.h5").write_bytes(b"fake")
        if chk and chk_every > 0 and istep % chk_every == 0:
            write_checkpoint(istep)
        if istep == partial_at:
            write_checkpoint(istep, partial=True)
        if flags["checkpoint"]:
            flags["checkpoint"] = False
            write_checkpoint(istep)
        print(f"STEP {istep} ends. TIME = {istep * DT!r} DT = {DT!r}", flush=True)
        if istep == crash_at:
            print("### ERROR   : fake crash", flush=True)
            return 3
        if flags["break"]:
            break
    if chk:
        write_checkpoint(istep)  # dump_last_timestep at the end or on a break
    print("THE END", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
