from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from adept import ergoExo
from adept._lpse2d_cpp.hfhi_diagnostics import growth, plot_hfhi


def config():
    cfg = yaml.safe_load(Path("configs/lpse-2d/hfhi.yaml").read_text())
    cfg["grid"]["tmax"] = "4fs"
    cfg["save"].update(diagnostic_steps=1, field_steps=4)
    cfg["hfhi"]["fit_start_ps"] = 0.001
    return cfg


def test_hfhi(tmp_path):
    exo = ergoExo()
    modules = exo._setup_(config(), str(tmp_path), log=False)
    mod = exo.adept_module
    result = exo._execute_simulation(modules, None)
    report = mod.post_process(result, tmp_path)

    def load(name):
        return xr.load_dataset(tmp_path / "binary" / f"{name}.xr", engine="h5netcdf")

    data, spectral, series = load("fields"), load("k-fields"), load("series")
    for key, ds in (("x", data), ("k", spectral), ("series", series)):
        xr.testing.assert_identical(ds, report[key])
    np.testing.assert_allclose(data["t (ps)"], [0, 0.002, 0.004])
    np.testing.assert_allclose(series["t (ps)"], np.arange(9) * 0.0005)
    assert data.e1_y.dtype == np.complex128
    assert data.e1_y.dims == ("t (ps)", "x (um)", "y (um)")
    fields = np.stack([data[f"e1_{axis}"] for axis in "xyz"], axis=-1)
    np.testing.assert_array_equal(fields, result["fields"])
    assert plot_hfhi(data, spectral, series, tmp_path / "rebuilt") == pytest.approx(report["metrics"])
    np.testing.assert_allclose(np.diff(data["background_density"], axis=0), 0.125 / 2400)
    np.testing.assert_allclose(
        abs(data["e0_y"][128]) ** 2 / mod.cfg["units"]["derived"]["E0_source"] ** 2,
        np.exp(-((data["y (um)"] / (5 * 0.351)) ** 2)),
    )
    s = mod.solver
    field = mod.state
    for i in range(8):
        field = s(i * s.dt, {"E1": field, "E0": mod.pump}, {}, E0_fn=lambda t: mod.pump)[1]
    np.testing.assert_allclose(fields[-1], field, atol=1e-12)

    def power(v):
        return np.sum(abs(np.fft.fft2(v, axes=(0, 1))[s.k_sq < 25]) ** 2)

    np.testing.assert_allclose(report["metrics"]["em_fraction"], power(s.transverse(field)) / power(field))
    for name in ("history.png", "localization.png", "spectrum.png"):
        for folder in ("plots", "rebuilt"):
            assert (tmp_path / folder / name).stat().st_size > 100


def test_fit():
    t = np.arange(8) * 0.1
    np.testing.assert_allclose(growth(t, np.exp(-2 * t)), [-2, 0], atol=1e-12)


def test_bad_cadence(tmp_path):
    cfg = config()
    cfg["save"]["field_steps"] = 3
    with pytest.raises(ValueError, match="field_steps"):
        ergoExo()._setup_(cfg, str(tmp_path), log=False)
