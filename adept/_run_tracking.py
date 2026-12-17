"""Host-side tracking for the ADEPT simulation command."""

import os
import re
import stat
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from traceback import format_exception
from uuid import uuid4

TRACKER_URL = "https://tracker.ergodic.io"
TOKEN_FILE_ENV = "ERGODIC_TRACKER_TOKEN_FILE"
AUTH_MODE_ENV = "TRACKER_AUTH_MODE"
TRACKING_BACKENDS = ("mlflow", "ergodic")
_hosted_run = ContextVar("adept_hosted_run", default=None)


def select_tracking(explicit, cfg, *, existing_run=False, restartable=False):
    """Choose a backend before opening either tracking service."""
    backend = explicit
    if backend is None and not existing_run:
        backend = cfg.get("tracking")
    if backend is not None and backend not in TRACKING_BACKENDS:
        raise ValueError(f"tracking must be one of {', '.join(TRACKING_BACKENDS)}")
    if existing_run or restartable:
        if backend == "ergodic":
            raise ValueError("Ergodic tracking currently supports fresh, non-restartable ADEPT runs only")
        return "mlflow"
    return backend or ("ergodic" if TOKEN_FILE_ENV in os.environ or AUTH_MODE_ENV in os.environ else "mlflow")


def _read_token(path):
    limit = 64 * 1024
    try:
        fd = os.open(os.path.expanduser(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as token_file:
            info = os.fstat(token_file.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.geteuid():
                raise ValueError(f"{TOKEN_FILE_ENV} must be a private regular file owned by this user")
            data = token_file.read(limit + 1)
    except OSError:
        raise ValueError(f"Cannot open {TOKEN_FILE_ENV}") from None

    token = data.rstrip(b"\r\n")
    if len(data) > limit or not re.fullmatch(rb"[a-zA-Z0-9._~+/-]+=*", token):
        raise ValueError(f"{TOKEN_FILE_ENV} must contain a single bearer token")
    return token.decode("ascii")


@contextmanager
def _tracker_client():
    token_file = os.environ.get(TOKEN_FILE_ENV)
    use_provider = token_file is None and AUTH_MODE_ENV in os.environ
    if not token_file and not use_provider:
        raise ValueError(
            f"Configure {AUTH_MODE_ENV} or set {TOKEN_FILE_ENV} to a file containing your Ergodic Tracker token"
        )

    token = _read_token(token_file) if token_file is not None else None
    try:
        from ergodic_tracker import Client
    except ImportError:
        raise RuntimeError("Install the Ergodic Tracker SDK as described in the ADEPT README") from None

    if use_provider:
        try:
            from ergodic_tracker import CredentialProvider
        except ImportError:
            raise RuntimeError("Upgrade the Ergodic Tracker SDK as described in the ADEPT README") from None
        url = os.environ.get("ERGODIC_TRACKER_URL") or TRACKER_URL
        with Client(url=url, credential_provider=CredentialProvider.from_env()) as client:
            yield client
        return

    try:
        with Client(url=TRACKER_URL, token=token) as client:
            yield client
    except Exception as exc:
        if token and token in "".join(format_exception(exc)):
            raise RuntimeError("Authenticated Ergodic Tracker request failed") from None
        raise


@contextmanager
def hosted_run(cfg):
    with _tracker_client() as client:
        experiment = client.experiment(cfg["mlflow"]["experiment"])
        with client.run(experiment["id"], cfg["mlflow"]["run"]) as run:
            context = _hosted_run.set(run)
            try:
                yield run
            finally:
                _hosted_run.reset(context)


def log_run_metrics(metrics, *, step=None):
    run = _hosted_run.get()
    if run is None:
        from . import patched_mlflow as mlflow

        if step is None:
            mlflow.log_metrics(metrics)
        elif mlflow.active_run() is not None:
            mlflow.log_metrics(metrics, step=step)
    elif metrics:
        _append_history(run, [(step if step is not None else 0, metrics)])


def log_metric_history(samples):
    """Send stepped traces in bounded requests while retaining each sample's simulation step."""
    run = _hosted_run.get()
    if run is None:
        for step, metrics in samples:
            log_run_metrics(metrics, step=step)
        return
    _append_history(run, samples)


def _append_history(run, samples):
    events = []
    for step, metrics in samples:
        timestamp = time.time_ns() // 1_000_000
        for key, value in metrics.items():
            events.append({"id": uuid4().hex, "key": key, "value": float(value), "step": step, "timestamp": timestamp})
            if len(events) == 500:
                run.append(events=events)
                events = []
    if events:
        run.append(events=events)


def log_run_params(cfg):
    run = _hosted_run.get()
    if run is None:
        from .utils import log_params

        log_params(cfg)
    else:
        from .utils import flatten_dict

        run.append(params={key: str(value) for key, value in flatten_dict(cfg).items()})


def log_run_artifacts(directory):
    run = _hosted_run.get()
    if run is None:
        from .utils import robust_log_artifacts

        robust_log_artifacts(directory)
    elif any(Path(directory).iterdir()):
        run.log_directory(directory, direct=True)
