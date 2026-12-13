import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from adept import ergoExo, patched_mlflow
from adept._run_tracking import TRACKER_URL, hosted_run, select_tracking
from tests.test_base.test_ergoExo import _tf1d_config


@pytest.fixture
def token_file(tmp_path, monkeypatch):
    path = tmp_path / "credential"
    path.write_text("fake-tracker-token\n")
    path.chmod(0o600)
    monkeypatch.setenv("ERGODIC_TRACKER_TOKEN_FILE", str(path))
    return path


def test_backend_selection(monkeypatch):
    monkeypatch.delenv("TRACKER_AUTH_MODE", raising=False)
    monkeypatch.delenv("ERGODIC_TRACKER_TOKEN_FILE", raising=False)
    assert select_tracking(None, {}) == "mlflow"
    monkeypatch.setenv("TRACKER_AUTH_MODE", "aws")
    assert select_tracking(None, {}) == "ergodic"
    monkeypatch.delenv("TRACKER_AUTH_MODE")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.invalid")
    monkeypatch.setenv("ERGODIC_TRACKER_TOKEN_FILE", "")
    assert select_tracking(None, {}) == "ergodic"
    assert select_tracking(None, {"tracking": "mlflow"}) == "mlflow"
    assert select_tracking("mlflow", {"tracking": "ergodic"}) == "mlflow"
    assert select_tracking("ergodic", {"tracking": "mlflow"}) == "ergodic"
    assert select_tracking(None, {"tracking": "ergodic"}, existing_run=True) == "mlflow"
    assert select_tracking(None, {}, restartable=True) == "mlflow"
    with pytest.raises(ValueError, match="fresh"):
        select_tracking("ergodic", {}, existing_run=True)


@pytest.mark.parametrize("content", ["", "two tokens", "a\nsecond", "x" * (64 * 1024 + 1)])
def test_invalid_token_rejected(token_file, content):
    token_file.write_text(content)
    with pytest.raises(ValueError, match="single bearer token"):
        with hosted_run({}):
            pytest.fail("An invalid token must fail before opening the client")


def test_shared_token_file_rejected(token_file):
    token_file.chmod(0o644)
    with pytest.raises(ValueError, match="private regular file"):
        with hosted_run({}):
            pytest.fail("A shared token file must fail before opening the client")


def test_symlink_token_file_rejected(token_file, monkeypatch):
    link = token_file.with_name("link")
    link.symlink_to(token_file)
    monkeypatch.setenv("ERGODIC_TRACKER_TOKEN_FILE", str(link))
    with pytest.raises(ValueError, match="Cannot open"):
        with hosted_run({}):
            pytest.fail("A token symlink must fail before opening the client")


@pytest.mark.parametrize("fail_upload", [False, True])
def test_hosted_run_tracks_setup_and_solve_without_mlflow(token_file, monkeypatch, fail_upload):
    class Run:
        id = "fake-run-id"

        def append(self, **payload):
            appended.append(payload)

        def log_directory(self, directory, *, direct):
            assert direct
            artifacts.update(path.name for path in Path(directory).rglob("*") if path.is_file())
            if fail_upload:
                raise RuntimeError("tracker upload failed")

    @contextmanager
    def run(experiment_id, run_name):
        assert experiment_id == "test-experiment-id"
        assert run_name == "test"
        try:
            yield Run()
        except Exception:
            statuses.append("failed")
            raise
        else:
            statuses.append("finished")

    def experiment(name):
        assert name == "tf1d-ions-test"
        return {"id": "test-experiment-id"}

    @contextmanager
    def client(*, url, token):
        assert url == TRACKER_URL
        assert token == "fake-tracker-token"
        yield SimpleNamespace(experiment=experiment, run=run)

    def unexpected_mlflow(*args, **kwargs):
        pytest.fail("Hosted execution called MLflow")

    artifacts, appended, statuses = set(), [], []
    monkeypatch.setitem(sys.modules, "ergodic_tracker", SimpleNamespace(Client=client))
    for name in ("start_run", "set_experiment", "log_params", "log_metrics", "log_artifacts"):
        monkeypatch.setattr(patched_mlflow, name, unexpected_mlflow)

    if fail_upload:
        with pytest.raises(RuntimeError, match="tracker upload failed"):
            ergoExo()._run_hosted(_tf1d_config())
        assert statuses == ["failed"]
    else:
        assert ergoExo()._run_hosted(_tf1d_config()) == Run.id
        assert statuses == ["finished"]
        assert {event["key"] for payload in appended for event in payload.get("events", [])} >= {
            "run_time",
            "postprocess_time",
        }
    assert {"array_config.pkl", "config.yaml", "derived_config.yaml", "units.yaml"} <= artifacts
    assert appended[0]["params"]["solver"] == "tf-1d"


def test_command_resumes_mlflow_run_without_replacing_setup(tmp_path, monkeypatch):
    import yaml

    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("TRACKER_AUTH_MODE", "aws")
    monkeypatch.delenv("ERGODIC_TRACKER_TOKEN_FILE", raising=False)
    client = patched_mlflow.tracking.MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment("historical", (tmp_path / "artifacts").as_uri())
    original_config = tmp_path / "config.yaml"
    original_config.write_text("# keep historical bytes\n" + yaml.safe_dump(_tf1d_config()))
    run_id = client.create_run(experiment_id).info.run_id
    client.log_artifact(run_id, str(original_config))
    client.log_param(run_id, "solver", "historical-parameter")
    client.set_terminated(run_id)

    cli = Path(__file__).resolve().parents[2] / "run.py"
    subprocess.run([sys.executable, str(cli), "--run_id", run_id], check=True)

    assert [entry.info.run_id for entry in client.search_runs([experiment_id])] == [run_id]
    resumed = client.get_run(run_id)
    assert resumed.info.status == "FINISHED"
    assert resumed.data.params["solver"] == "historical-parameter"
    assert "run_time" in resumed.data.metrics
    download = client.download_artifacts(run_id, "config.yaml")
    assert Path(download).read_bytes() == original_config.read_bytes()


def test_cli_passes_provider_through_open_run(tmp_path, monkeypatch):
    import run

    checkout = tmp_path / "deck"
    checkout.with_suffix(".yaml").write_text("solver: envelope-2d\nmlflow: {experiment: provider-test, run: refresh}\n")
    monkeypatch.setenv("TRACKER_AUTH_MODE", "aws")
    monkeypatch.delenv("ERGODIC_TRACKER_TOKEN_FILE", raising=False)
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.setenv("ERGODIC_TRACKER_URL", "https://tracker.example.test")
    monkeypatch.setattr(sys, "argv", ["run.py", "--cfg", str(checkout)])

    class Provider:
        token = "initial"

    provider = Provider()
    seen = []

    @contextmanager
    def tracker_client(*, url, credential_provider):
        assert url == "https://tracker.example.test"
        assert credential_provider is provider
        yield SimpleNamespace(
            experiment=lambda _: {"id": "experiment"},
            run=tracker_run,
        )

    @contextmanager
    def tracker_run(experiment, name):
        assert (experiment, name) == ("experiment", "refresh")
        yield SimpleNamespace(append=lambda: seen.append(provider.token))

    def simulate(_self, cfg):
        with hosted_run(cfg) as active:
            active.append()
            provider.token = "refreshed"
            active.append()

    monkeypatch.setitem(
        sys.modules,
        "ergodic_tracker",
        SimpleNamespace(Client=tracker_client, CredentialProvider=SimpleNamespace(from_env=lambda: provider)),
    )
    monkeypatch.setattr(ergoExo, "_run_hosted", simulate)
    run.main()
    assert seen == ["initial", "refreshed"]
