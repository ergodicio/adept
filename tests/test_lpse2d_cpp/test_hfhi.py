from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
import yaml

from adept import _run_tracking, ergoExo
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
    hosted = Mock()
    token = _run_tracking._hosted_run.set(hosted)
    try:
        report = mod.post_process(result, tmp_path)
    finally:
        _run_tracking._hosted_run.reset(token)
    samples = [
        event
        for call in hosted.append.call_args_list
        for event in call.kwargs["events"]
        if event["key"] == "trace_em_fraction"
    ]
    assert [event["step"] for event in samples] == list(range(9))
    np.testing.assert_allclose([event["value"] for event in samples], report["series"].em_fraction)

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

    # Independent in-plane curl formula for transverse power away from the origin.
    np.testing.assert_array_equal(fields[..., 2], 0)
    ex, ey = np.fft.fft2(fields[-1, ..., :2], axes=(0, 1)).transpose(2, 0, 1)
    kx, ky = [2 * np.pi * np.fft.fftfreq(n, 0.125) for n in ex.shape]
    k2 = kx[:, None] ** 2 + ky[None, :] ** 2
    nz = (k2 > 0) & (k2 < 25)
    power = abs(ex) ** 2 + abs(ey) ** 2
    curl = kx[:, None] * ey - ky[None, :] * ex
    transverse = np.sum(abs(curl[nz]) ** 2 / k2[nz])
    metrics = report["metrics"]
    np.testing.assert_allclose(metrics["em_fraction_nonzero"], transverse / power[nz].sum())
    np.testing.assert_allclose(metrics["zero_mode_fraction"], power[0, 0] / power[k2 < 25].sum())
    np.testing.assert_allclose(metrics["em_fraction"], (transverse + power[0, 0]) / power[k2 < 25].sum())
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


def test_hfhi_combined_step_against_numpy(tmp_path):
    """Check one complete driven step including detuning, both light substeps and edge loss."""
    exo = ergoExo()
    exo._setup_(config(), str(tmp_path), log=False)
    mod = exo.adept_module
    s = mod.solver
    assert s.n_sub == 2
    np.testing.assert_allclose(s.wp0, np.pi * 299.792458 / 0.351)
    # Include all three components, an exact uniform term, and nonuniform edge values.
    x = np.asarray(mod.cfg["grid"]["x"])[:, None] - 16
    y = np.asarray(mod.cfg["grid"]["y"])[None, :]
    seed = np.exp(2j * np.pi * (x / 32 + 2 * y / 24))
    initial = np.stack([seed, 1 + 0.5j * seed, seed.conj()], axis=-1)
    pump = np.asarray(mod.pump)
    field = initial.copy()
    dt = 0.00025
    kx, ky = np.meshgrid(*(2 * np.pi * np.fft.fftfreq(n, 0.125) for n in seed.shape), indexing="ij")
    k = np.stack([kx, ky, np.zeros_like(kx)], axis=-1)
    k2 = kx**2 + ky**2
    band = np.asarray(mod.cfg["grid"]["low_pass_filter_grid"])
    loss = np.exp(-80 * dt * (np.maximum(0, (abs(x) - 10) / 6) ** 3 + np.maximum(0, (abs(y) - 8) / 4) ** 3))
    phase = np.exp(-1j * dt * s.wp0 / 2 * ((0.241 + x / 2400) / 0.25 - 1))

    def fft(a):
        return np.fft.fft2(a, axes=(0, 1))

    def inverse(a):
        return np.fft.ifft2(a, axes=(0, 1))

    for _ in range(2):
        field *= phase[..., None]
        grad = inverse(1j * k * (band * fft(pump[..., 1] * field[..., 1].conj()))[..., None])
        div = inverse(1j * band * np.sum(k * fft(field), axis=-1))
        field -= 1j * dt * s.e / (4 * s.me * s.w0) * (grad - pump * div.conj()[..., None])
        coeff = fft(field)
        longitudinal = k * (np.sum(k * coeff, axis=-1) / np.where(k2 == 0, 1, k2))[..., None]
        light = np.exp(-1j * dt * s.c**2 * k2 / (2 * s.wp0))
        plasma = np.exp(-1j * dt * 3 * (4 / 511) * s.c**2 * k2 / (2 * s.wp0))
        propagated = light[..., None] * (coeff - longitudinal) + plasma[..., None] * longitudinal
        field = inverse(propagated * band[..., None]) * loss[..., None]
    _, actual, _ = s(0.0, {"E1": initial, "E0": mod.pump}, {}, E0_fn=lambda t: mod.pump)
    np.testing.assert_allclose(actual, field, atol=1e-12, rtol=1e-12)
