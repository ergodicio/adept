import json
from unittest.mock import Mock

import numpy as np
import pytest

from benchmarks.hfhi.__main__ import ARCHIVE, INPUTS, fetch
from benchmarks.hfhi.cases import MODES, PLASMAS, cases, select
from benchmarks.hfhi.modes import similarity


def test_published_cases():
    configs = cases()
    ids = json.loads(ARCHIVE.read_text())
    assert configs.keys() == ids.keys()
    assert len(set(ids.values())) == 33
    assert len(select(configs, ["controls", "boxes", "matched", "modes"])) == 33
    assert tuple(select(configs, ["modes"])) == MODES
    for prefix, xi in [("xi07", 0.7), ("xi1", 1)]:
        for row, (intensity, length, temp, wave) in enumerate(PLASMAS, 1):
            f = configs[f"{prefix}row{row}"]["hfhi"]["f_number"]
            assert f / 8 * (intensity / 3) ** (-0.292) * (length / 600) ** (-0.490) * (temp / 4) ** 0.835 * (
                wave / 351
            ) ** (-0.093) == pytest.approx(xi)
    assert configs["grid-f5"]["grid"]["dx"] == "0.1um"
    assert configs["reference-f5"]["grid"]["dx"] == "0.125um"


def test_overlap_preserves_relative_phase():
    x = np.array([1, 1j])
    assert similarity(x, -3j * x) == pytest.approx(1)
    assert similarity(x, x.conj()) == pytest.approx(0)


def test_fetch_stages_a_complete_case(tmp_path):
    client = Mock()
    run = client.attach.return_value
    run.get.return_value = {"name": "f3", "status": "finished", "revision": "rev"}
    run.download_artifact.side_effect = OSError
    with pytest.raises(OSError):
        fetch(client, tmp_path, "f3", "id")
    assert not (tmp_path / "f3").exists()
    run.download_artifact.side_effect = lambda key, path, revision: path.write_text(key + revision)
    fetch(client, tmp_path, "f3", "id")
    for key in INPUTS:
        assert (tmp_path / "f3" / key).read_text() == key + "rev"
    fetch(client, tmp_path, "f3", "id")
    assert run.download_artifact.call_count == len(INPUTS) + 1
    with pytest.raises(ValueError, match="Different run"):
        fetch(client, tmp_path, "f3", "other")


def test_density_scan_keeps_optics_fixed():
    from benchmarks.hfhi.density import ENDPOINTS, density_case

    assert sum(map(len, ENDPOINTS.values())) == 6
    for length in ENDPOINTS:
        name, cfg = density_case(length, 8)
        expected = cases()["xi1row1"]
        expected["mlflow"]["run"] = name
        expected["hfhi"]["scale_length_um"] = length
        assert cfg == expected


def test_tracker_trace_batches_keep_all_steps():
    from adept._run_tracking import _hosted_run, log_metric_history

    run = Mock()
    token = _hosted_run.set(run)
    try:
        log_metric_history((i * 20, {"time_ps": i / 100, "trace_em_fraction": i / 400}) for i in range(401))
    finally:
        _hosted_run.reset(token)
    batches = [call.kwargs["events"] for call in run.append.call_args_list]
    assert [len(b) for b in batches] == [500, 302]
    trace = [e for b in batches for e in b if e["key"] == "trace_em_fraction"]
    assert [e["step"] for e in trace] == list(range(0, 8001, 20))
    assert trace[-1]["value"] == 1
