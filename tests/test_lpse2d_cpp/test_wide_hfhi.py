import numpy as np

from adept import ergoExo
from adept._lpse2d_cpp.modules.wide import WideHFHI
from experiments.res187.report import render
from experiments.res187.run import deck


def build(case, tmp_path):
    cfg = deck(case)
    cfg["grid"].update(ymin="-10um", ymax="10um", tmax="0.004ps")
    cfg["save"].update(diagnostic_steps=2, field_steps=4)
    cfg["hfhi"]["fit_start_ps"] = 0
    if case == "absorb":
        cfg["hfhi"].update(taper_start_um=8, dark_start_um=9)
    runner = ergoExo()
    runner._setup_(cfg, str(tmp_path), WideHFHI, log=False)
    runner.adept_module.output = tmp_path
    return runner.adept_module


def test_matched_domains(tmp_path):
    long = build("long", tmp_path)
    short = build("short", tmp_path)
    np.testing.assert_allclose(long.flux.mean(axis=1), 1, atol=1e-12)
    np.testing.assert_array_equal(short.pump, long.pump[-640:])
    np.testing.assert_array_equal(short.state, long.state[-640:])
    np.testing.assert_array_equal(short.x, long.x[-640:])
    plane = build("plane", tmp_path)
    np.testing.assert_array_equal(plane.state, long.state)
    np.testing.assert_allclose(plane.flux, 1, atol=1e-12)


def test_transverse_control(tmp_path):
    ref = build("wide", tmp_path)
    mod = build("absorb", tmp_path)
    y = abs(mod.cfg["grid"]["y"])
    np.testing.assert_array_equal(mod.state, ref.state)
    np.testing.assert_array_equal(mod.pump[:, y < 8], ref.pump[:, y < 8])
    assert not np.any(mod.pump[:, y > 9])
    assert np.all(mod.solver.boundary[:, y > 9] < ref.solver.boundary)
    assert np.all(mod.solver.boundary[:, y < 9] == ref.solver.boundary)
    result = mod({})
    assert result["frames"].shape == (3, 4, 240, 40)
    assert np.isfinite(result["stats"]).all()
    np.testing.assert_allclose(result["frames"].sum(1).mean((1, 2)), result["stats"][::2, 0] ** 2, atol=0, rtol=1e-10)

    render(result, tmp_path / "plots", "absorb")
    assert len(list((tmp_path / "plots").glob("*.png"))) == 6
    assert (tmp_path / "plots" / "00-overview.png").read_bytes().startswith(b"\x89PNG")
