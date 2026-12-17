"""Quasilinear evolution of the electron distribution (terms.qle; LPSE qle.*) -- plan 2 K.1."""

from copy import deepcopy

import numpy as np
import pytest
import yaml
from jax import numpy as jnp

from adept._lpse2d_cpp.parity import deck_path


def _cfg(ny_box="0.02um", xmax="12.8um", nv=121, v_max=0.4, **qle):
    from adept._lpse2d_cpp.helpers import (
        get_density_profile,
        get_derived_quantities,
        get_solver_quantities,
        write_units,
    )

    with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
        cfg = yaml.safe_load(fi)
    cfg = deepcopy(cfg)
    cfg["grid"].update(
        {"ymax": ny_box, "ymin": f"-{ny_box}", "xmax": xmax, "dx": "0.05um", "tmax": "10fs", "dt": "1fs"}
    )
    cfg["terms"]["qle"] = {"active": True, "nv": nv, "v_max": v_max, "landau_evolution": True, **qle}
    cfg["terms"]["epw"]["damping"]["landau_form"] = "lpse"
    write_units(cfg)
    cfg = get_derived_quantities(cfg)
    cfg["grid"] = get_solver_quantities(cfg)
    cfg["grid"]["background_density"] = get_density_profile(cfg)
    return cfg


def _line(cfg, k_lambda_d, amplitude, width=2.0):
    """A 7-mode spectral line about ``k lambda_D`` on the ky = 0 row: ``phi_k`` (nx, ny) with
    Fourier coefficients ``amplitude exp(-(dj / width)^2 / 2)``, and the centre index."""
    d = cfg["units"]["derived"]
    lam_d = np.sqrt(d["vte_sq"]) / d["wp0"]
    kx = np.asarray(cfg["grid"]["kx"])
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    i = int(np.argmin(np.abs(kx * lam_d - k_lambda_d)))
    line = np.arange(i - 3, i + 4)
    amps = amplitude * np.exp(-0.5 * ((line - i) / width) ** 2)
    phi_k = np.zeros((nx, ny), dtype=complex)
    phi_k[line, 0] = amps * nx * ny
    return jnp.asarray(phi_k), i, line, amps


@pytest.mark.parametrize("ny_box", ["0.02um", "3.2um"])
def test_landau_rate_of_the_maxwellian_is_the_analytic_one(ny_box):
    from adept._lpse2d_cpp.core.epw import analytic_landau_rate
    from adept._lpse2d_cpp.core.qle import QuasilinearEvolution, initial_vdf

    cfg = _cfg(ny_box, v_max=0.3)
    qle = QuasilinearEvolution(cfg)
    gamma = np.asarray(qle._slope_rate(jnp.asarray(initial_vdf(cfg))))  # the raw (LPSE) slope functional
    analytic = np.asarray(analytic_landau_rate(cfg))
    valid = np.asarray(qle.k_valid) & (analytic > 1e-3 * cfg["units"]["derived"]["wp0"])
    ratio = gamma[valid] / analytic[valid]
    assert valid.sum() > 20
    assert abs(np.median(ratio) - 1.0) < 0.04
    assert ratio.min() > 0.85 and ratio.max() < 1.05
    # the slope functional is 0 where the mode's phase velocity is off the velocity grid (LPSE)
    assert np.all(gamma[~np.asarray(qle.k_valid)] == 0.0)


@pytest.mark.parametrize("ny_box", ["0.02um", "3.2um"])
@pytest.mark.parametrize("form", ["relativistic", "lpse"])
def test_evolved_rate_starts_at_the_fluid_rate(ny_box, form):
    """landau_evolution calibrates the slope functional per mode to the configured fluid rate (form,
    landau_lower_threshold, landau_multiplier): on the Maxwellian it returns that rate (rtol 1e-12),
    off the velocity grid included (the raw functional was 1.4-13x the relativistic rate at 4 keV and
    0 off the grid). A flattened slope scales it by the slope ratio."""
    from adept._lpse2d_cpp.core.epw import analytic_landau_rate
    from adept._lpse2d_cpp.core.qle import QuasilinearEvolution, initial_vdf

    cfg = _cfg(ny_box, v_max=0.3)
    damping = cfg["terms"]["epw"]["damping"]
    damping["landau_form"] = form
    fluid0 = np.asarray(analytic_landau_rate(cfg))
    rates = np.unique(fluid0[fluid0 > 0])
    k20 = len(rates) // 5
    damping["landau_lower_threshold"] = float(0.5 * (rates[k20] + rates[k20 + 1]))  # between two mode rates
    damping["landau_multiplier"] = 1.7
    qle = QuasilinearEvolution(cfg)
    f0 = jnp.asarray(initial_vdf(cfg))
    fluid = np.asarray(analytic_landau_rate(cfg))
    gamma = np.asarray(qle.landau_rate(f0))
    np.testing.assert_allclose(gamma, fluid, rtol=1e-12, atol=1e-12 * np.max(fluid))
    assert np.any(fluid[~np.asarray(qle.k_valid)] > 0.0)  # off-grid modes keep a non-zero fluid rate
    # the rate follows the slope: half the distribution (half of every gradient) halves the
    # unthresholded rate of every mode on the grid (rtol 1e-12)
    damping["landau_lower_threshold"] = 0.0
    qle = QuasilinearEvolution(cfg)
    half = np.asarray(qle.landau_rate(0.5 * f0))
    full = np.asarray(qle.landau_rate(f0))
    on = np.asarray(qle.k_valid)
    np.testing.assert_allclose(half[on], 0.5 * full[on], rtol=1e-12, atol=1e-300)


def test_diffusion_tensor_conserves_wave_plus_electron_energy():
    """The electron heating ``-n m int v D f' dv`` of a spectral line equals the wave-energy
    loss ``sum 2 gamma_L W_k`` (kinetic energy factor ``d(w eps)/dw``): 1 % at k lambda_D 0.15;
    at 0.25 the O((k lambda_D)^4) convention mismatch (Bohm-Gross vs kinetic) shows."""
    from adept._lpse2d_cpp.core.epw import analytic_landau_rate
    from adept._lpse2d_cpp.core.qle import QuasilinearEvolution, initial_vdf

    cfg = _cfg(xmax="25.6um", nv=481, v_max=0.6)
    d = cfg["units"]["derived"]
    wpe, vte_sq, e, me = d["wp0"], d["vte_sq"], d["e"], d["me"]
    kx = np.asarray(cfg["grid"]["kx"])
    qle = QuasilinearEvolution(cfg)
    f0 = np.asarray(initial_vdf(cfg))
    fp = np.gradient(f0, qle.dv)
    v = np.asarray(qle.v)
    n_m = wpe**2 * me**2 / (4.0 * np.pi * e**2)  # n_e m_e
    gamma = np.asarray(analytic_landau_rate(cfg))[:, 0]
    for k_lambda_d, tol in ((0.15, 0.03), (0.25, 0.08)):
        phi_k, _, line, amps = _line(cfg, k_lambda_d, 1e-11)
        c = np.asarray(qle.diffusion_tensor(phi_k))[:, 0]
        assert np.all(c >= 0.0) and np.count_nonzero(c) > 4
        heating = -n_m * np.sum(v * c * fp) * qle.dv
        loss = 0.0
        for j, a in zip(line, amps, strict=True):
            k = kx[j]
            omega = np.sqrt(wpe**2 + 3.0 * vte_sq * k**2)
            energy_factor = 1.0 + (wpe**2 + 9.0 * k**2 * vte_sq) / omega**2
            loss += 2.0 * gamma[j] * (k * a) ** 2 / (16.0 * np.pi) * energy_factor
        assert abs(heating / loss - 1.0) < tol, (k_lambda_d, heating / loss)


@pytest.mark.parametrize("form", ["relativistic", "lpse"])
@pytest.mark.parametrize("evolution", [True, False])
@pytest.mark.parametrize("thresholded", [False, True])
def test_exchange_balances_with_the_applied_rate(form, evolution, thresholded):
    """Each mode's diffusion carries the coupling of the Landau rate applied to it (form, multiplier,
    threshold; the evolved or the static rate), so a spectral line's electron heating equals its wave
    loss sum 2 gamma_applied W_k on the Maxwellian, with the tolerances of
    test_diffusion_tensor_conserves_wave_plus_electron_energy (3 % at k lambda_D 0.15, 8 % at 0.25).
    With a threshold between two modes of the 0.25 line, that line still balances, the 0.15 line (all
    below it) and a thresholded mode alone heat nothing (exact). The QLE refuses landau: false."""
    from adept._lpse2d_cpp.core.epw import analytic_landau_rate
    from adept._lpse2d_cpp.core.qle import QuasilinearEvolution, initial_vdf

    cfg = _cfg(xmax="25.6um", nv=481, v_max=0.6, landau_evolution=evolution)
    damping = cfg["terms"]["epw"]["damping"]
    damping["landau_form"] = form
    damping["landau_multiplier"] = 1.3
    d = cfg["units"]["derived"]
    wpe, vte_sq, e, me = d["wp0"], d["vte_sq"], d["e"], d["me"]
    kx = np.asarray(cfg["grid"]["kx"])
    lam = np.sqrt(vte_sq) / wpe
    rate_form = np.asarray(analytic_landau_rate(cfg))[:, 0] / 1.3  # the form, before the multiplier
    i25 = int(np.argmin(np.abs(kx * lam - 0.25)))
    # a threshold between two modes of the 0.25 line: its lower modes are zeroed, the rest kept
    if thresholded:
        damping["landau_lower_threshold"] = float(0.5 * (rate_form[i25 - 1] + rate_form[i25]))
    qle = QuasilinearEvolution(cfg)
    f0 = jnp.asarray(initial_vdf(cfg))
    fp = np.gradient(np.asarray(f0), qle.dv)
    v = np.asarray(qle.v)
    n_m = wpe**2 * me**2 / (4.0 * np.pi * e**2)
    applied = np.asarray(qle.landau_rate(f0) if evolution else analytic_landau_rate(cfg))[:, 0]
    coupling = qle.coupling(f0)
    assert applied[i25] > 0.0 and (applied[i25 - 1] == 0.0) == thresholded
    for k_lambda_d, tol in ((0.15, 0.03), (0.25, 0.08)):
        phi_k, _, line, amps = _line(cfg, k_lambda_d, 1e-11)
        c = np.asarray(qle.diffusion_tensor(phi_k, coupling))[:, 0]
        heating = -n_m * np.sum(v * c * fp) * qle.dv
        if thresholded and k_lambda_d == 0.15:
            assert np.all(applied[line] == 0.0) and np.all(c == 0.0)
            continue
        loss = 0.0
        for j, a in zip(line, amps, strict=True):
            k = kx[j]
            omega = np.sqrt(wpe**2 + 3.0 * vte_sq * k**2)
            energy_factor = 1.0 + (wpe**2 + 9.0 * k**2 * vte_sq) / omega**2
            loss += 2.0 * applied[j] * (k * a) ** 2 / (16.0 * np.pi) * energy_factor
        assert abs(heating / loss - 1.0) < tol, (form, evolution, k_lambda_d, heating / loss)
    # every mode the solver retains takes part, the rounded band-edge modes beyond the continuous
    # cutoff pi / dx * low_pass_filter included (PR #378 review): on the grid, coupled, and its
    # heating balances its loss (8 %, the k lambda_D 0.25 tolerance; these sit at 0.295)
    band = np.asarray(cfg["grid"]["low_pass_filter_grid"])[:, 0] > 0
    edge = np.nonzero(band & (np.abs(kx) > np.pi / cfg["grid"]["dx"] * cfg["grid"]["low_pass_filter"]))[0]
    assert edge.size > 0 and np.all(np.asarray(qle.k_valid)[edge, 0])
    for j in edge:
        one = np.zeros((cfg["grid"]["nx"], cfg["grid"]["ny"]), dtype=complex)
        one[j, 0] = 1e-11 * cfg["grid"]["nx"] * cfg["grid"]["ny"]
        c = np.asarray(qle.diffusion_tensor(jnp.asarray(one), coupling))[:, 0]
        heating = -n_m * np.sum(v * c * fp) * qle.dv
        k = kx[j]
        omega = np.sqrt(wpe**2 + 3.0 * vte_sq * k**2)
        energy_factor = 1.0 + (wpe**2 + 9.0 * k**2 * vte_sq) / omega**2
        loss = 2.0 * applied[j] * (k * 1e-11) ** 2 / (16.0 * np.pi) * energy_factor
        assert loss > 0.0 and abs(heating / loss - 1.0) < 0.08, (j, heating / loss)
    # a thresholded mode alone heats nothing
    single = np.zeros((cfg["grid"]["nx"], cfg["grid"]["ny"]), dtype=complex)
    single[i25 - 1, 0] = 1e-11 * cfg["grid"]["nx"] * cfg["grid"]["ny"]
    single_c = np.asarray(qle.diffusion_tensor(jnp.asarray(single), coupling))
    assert np.all(single_c == 0.0) if thresholded else np.any(single_c > 0.0)
    damping["landau"] = False
    with pytest.raises(ValueError, match=r"terms\.qle needs terms\.epw\.damping\.landau"):
        QuasilinearEvolution(cfg)


@pytest.mark.parametrize(
    "ny_box, xmax, nv, k_lambda_d, angles",
    [
        ("0.02um", "128um", 481, 0.2, None),  # 12 adjacent modes on a long box
        ("1.6um", "12.8um", 241, None, [(0.2, 0.0), (0.2, 30.0), (0.25, 60.0), (0.3, 45.0)]),  # oblique 2-D modes
    ],
)
def test_every_damped_mode_heats_the_electrons(ny_box, xmax, nv, k_lambda_d, angles):
    """C_ij deposits each mode's resonance as a cell average, so a mode's electron heating
    n m / vte^2 int v . C . v f d^nv matches its exact quasilinear rate
    n m (pi/2)(e/m)^2 |k| a^2 v_phase^2 f_1(v_phase) / vte^2 for every mode, however fine the k grid
    (the node-sampled tensor gave 0 for all 12 modes at Lx = 128 um with nv = 100). Tolerance 3 %:
    the O(dv^2) cell-average error (development check: <= 1.1 % in 1-D at nv 481, <= 1.7 % in 2-D at
    nv 241)."""
    from adept._lpse2d_cpp.core.qle import QuasilinearEvolution, initial_vdf

    cfg = _cfg(ny_box, xmax=xmax, nv=nv, v_max=0.6)
    d = cfg["units"]["derived"]
    wpe, vte_sq, e, me = d["wp0"], d["vte_sq"], d["e"], d["me"]
    kx, ky = np.asarray(cfg["grid"]["kx"]), np.asarray(cfg["grid"]["ky"])
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    qle = QuasilinearEvolution(cfg)
    f0 = np.asarray(initial_vdf(cfg))
    v = np.asarray(qle.v)
    n_m = wpe**2 * me**2 / (4.0 * np.pi * e**2)
    lam = np.sqrt(vte_sq) / wpe
    if angles is None:
        i = int(np.argmin(np.abs(kx * lam - k_lambda_d)))
        modes = [(j, 0) for j in range(i - 6, i + 6)]
    else:
        modes = []
        for kl, ang in angles:
            kt, a = kl / lam, np.deg2rad(ang)
            modes.append((int(np.argmin(np.abs(kx - kt * np.cos(a)))), int(np.argmin(np.abs(ky - kt * np.sin(a))))))
    amp = 1e-11
    for i, j in modes:
        phi_k = np.zeros((nx, ny), dtype=complex)
        phi_k[i, j] = amp * nx * ny
        c = np.asarray(qle.diffusion_tensor(jnp.asarray(phi_k)))
        if qle.ndim == 1:
            heating = n_m / vte_sq * np.sum(c[:, 0] * v**2 * f0) * qle.dv
        else:
            vx, vy = np.meshgrid(v, v, indexing="ij")
            vcv = c[..., 0] * vx**2 + 2.0 * c[..., 2] * vx * vy + c[..., 1] * vy**2
            heating = n_m / vte_sq * np.sum(vcv * f0) * qle.dv**2
        k = np.hypot(kx[i], ky[j])
        v_ph = np.sqrt(wpe**2 + 3.0 * vte_sq * k**2) / k
        f1 = np.exp(-(v_ph**2) / (2.0 * vte_sq)) / np.sqrt(2.0 * np.pi * vte_sq)
        exact = n_m * 0.5 * np.pi * (e / me) ** 2 * k * amp**2 * v_ph**2 * f1 / vte_sq
        assert abs(heating / exact - 1.0) < 0.03, ((i, j), heating / exact)


@pytest.mark.parametrize("ny_box", ["0.02um", "1.6um"])
def test_a_driven_line_flattens_f_and_reduces_its_landau_rate(ny_box):
    from adept._lpse2d_cpp.core.epw import analytic_landau_rate
    from adept._lpse2d_cpp.core.qle import QuasilinearEvolution, initial_vdf

    cfg = _cfg(ny_box, thermalization_probability=[0.0, 0.0])
    d = cfg["units"]["derived"]
    qle = QuasilinearEvolution(cfg)
    phi_k, i, _, _ = _line(cfg, 0.25, 1e-11)  # w_b / wpe = 0.03
    f = jnp.asarray(initial_vdf(cfg))
    gamma0 = np.asarray(analytic_landau_rate(cfg))[i, 0]
    kx = np.asarray(cfg["grid"]["kx"])
    v_res = np.sqrt(d["wp0"] ** 2 + 3.0 * d["vte_sq"] * kx[i] ** 2) / kx[i]
    v = np.asarray(qle.v)
    j = int(np.argmin(np.abs(v - v_res)))

    def slope(f):
        fr = np.asarray(f) if qle.ndim == 1 else np.asarray(f).sum(axis=1) * qle.dv
        return (fr[j + 2] - fr[j - 2]) / (4.0 * qle.dv)

    slope0 = slope(f)
    for _ in range(5):
        f = qle.evolve_vdf(f, phi_k, 0.02)
    gamma = np.asarray(qle.landau_rate(f))[i, 0]
    assert 0.0 <= gamma / gamma0 < 0.7  # damping reduced by the plateau (to a few % here)
    assert 0.0 < slope(f) / slope0 < 0.85  # the +-2-cell difference smears the narrow plateau
    assert np.all(np.asarray(f) >= 0.0)
    np.testing.assert_allclose(np.sum(np.asarray(f)) * qle.dv**qle.ndim, qle.volume0, rtol=1e-12)


# ---- reverse-mode gradients through the explicit update (PR #378 review) ---------------------------
# The sub-cycle count is data-dependent; as a lax.fori_loop with a traced bound it lowered to a
# while loop that JAX cannot transpose, so jax.grad raised. Criterion fixed before the run: with the
# sub-cycle count held (asserted equal at a and a +- h, and > 1 so the loop is exercised) the update
# is smooth in the line amplitude a, so jax.grad equals the central difference (h = 1e-4 a) to
# rtol 1e-6 (truncation ~1e-9, round-off ~1e-9) for the heating moment and the line's Landau rate.


@pytest.mark.parametrize("ny_box", ["0.02um", "1.6um"])
def test_explicit_update_is_reverse_mode_differentiable(ny_box):
    import jax

    from adept._lpse2d_cpp.core.qle import QuasilinearEvolution, initial_vdf

    cfg = _cfg(ny_box, thermalization_probability=[0.0, 0.0], nv=121 if ny_box == "0.02um" else 61)
    qle = QuasilinearEvolution(cfg)
    phi_k, i, _, _ = _line(cfg, 0.25, 1e-11)
    f0 = jnp.asarray(initial_vdf(cfg))
    dt, a0, h = 0.02, 1.0, 1.0e-4
    v = qle.v
    v_sq = v**2 if qle.ndim == 1 else v[:, None] ** 2 + v[None, :] ** 2

    def n_needed(a):
        c_max = float(jnp.max(jnp.abs(qle.diffusion_tensor(a * phi_k))))
        return np.ceil(dt / (qle.dv**2 / (2.0 * qle.ndim * c_max))) * qle.subcycling

    assert 1 < n_needed(a0) <= qle.max_subcycles
    assert n_needed(a0 - h * a0) == n_needed(a0) == n_needed(a0 + h * a0)

    objectives = {
        "heating": jax.jit(lambda a: jnp.sum(v_sq * qle.evolve_vdf(f0, a * phi_k, dt))),
        "landau": jax.jit(lambda a: qle.landau_rate(qle.evolve_vdf(f0, a * phi_k, dt))[i, 0]),
    }
    for name, fun in objectives.items():
        value = float(fun(a0))
        grad = float(jax.grad(fun)(a0))
        fd = (float(fun(a0 + h * a0)) - float(fun(a0 - h * a0))) / (2.0 * h * a0)
        assert abs(fd) * a0 > 1.0e-8 * abs(value), (name, value, fd)  # the objective responds
        assert grad == pytest.approx(fd, rel=1.0e-6), (name, grad, fd)


def test_qle_in_a_run_writes_the_vdf_and_evolves_the_srs_mode_damping():
    from adept import ergoExo
    from adept._lpse2d_cpp.core.epw import analytic_landau_rate

    with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
        cfg = yaml.safe_load(fi)
    cfg["grid"].update({"ymax": "0.02um", "ymin": "-0.02um", "xmax": "40um", "tmax": "0.6ps", "dx": "50nm"})
    cfg["terms"]["qle"] = {"active": True, "nv": 121, "v_max": 0.5, "landau_evolution": True, "update_every": 5}
    cfg["terms"]["epw"]["damping"]["landau_form"] = "lpse"
    # A fixed noise realization, for reproducibility. The flattening criterion below is the minimum
    # over the saved times, not the last sample: the resonance flattens and then, on the 0.13 vte grid,
    # the narrow plateau's steep upper edge can move back onto it -- at seeds 3 and 6 the rate ratio
    # fell to 0.17 / 0.14 and ended at 1.15 / 1.06, so the old last-sample check failed for 2 of seeds
    # 1-6 (and in CI with an unpinned seed: 1.074). Criterion and seed (101) were fixed before the
    # validation runs (2026-10-08, macOS CPU float64): the minimum ratio was 0.16-0.27 at fresh seeds
    # 101-108 and <= 0.22 at 2, 3, 5, 6.
    cfg["terms"]["epw"]["source"]["noise_seed"] = 101
    cfg["units"]["laser intensity"] = "3.0e+15W/cm^2"
    cfg["terms"]["light"] = {"pump_depletion": True}  # SRS saturates by depleting the pump
    cfg["terms"]["epw"]["boundary"]["x"] = "absorbing"
    cfg["save"]["fields"]["t"].update({"tmax": "0.6ps", "dt": "0.1ps"})
    cfg["mlflow"]["run"] = "qle-run"
    exo = ergoExo()
    modules = exo.setup(cfg)
    sol, ppo, _ = exo(modules)
    result = sol["solver result"]
    dcfg = exo.adept_module.cfg
    vdf = ppo["vdf"]["vdf"].values
    dv = float(np.diff(ppo["vdf"]["vx (um per ps)"].values)[0])
    np.testing.assert_allclose(vdf[-1].sum() * dv, vdf[0].sum() * dv, rtol=1e-10)
    assert np.all(vdf >= 0.0)
    assert "gamma_L" in ppo["k"]
    phi = np.asarray(result.ys["fields"]["epw"]).view(np.complex128)
    assert np.all(np.isfinite(phi))
    gamma = np.asarray(result.ys["fields"]["gamma_L"])
    analytic = np.asarray(analytic_landau_rate(dcfg))
    d = dcfg["units"]["derived"]
    kx = np.asarray(dcfg["grid"]["kx"])
    band = (kx * np.sqrt(d["vte_sq"]) / d["wp0"] > 0.12) & (kx * np.sqrt(d["vte_sq"]) / d["wp0"] < 0.3)
    i = int(np.argmax(np.where(band, np.abs(phi[-1, :, 0]), 0.0)))  # the SRS mode
    assert analytic[i, 0] > 0.0
    ratio = gamma[:, i, 0] / analytic[i, 0]
    np.testing.assert_allclose(ratio[0], 1.0, rtol=1e-12)  # the analytic rate at t = 0
    assert abs(ratio[1] - 1.0) < 0.08  # the Maxwellian rate on the coarse (0.13 vte) velocity grid
    # the grown SRS mode has flattened its resonance at some saved time
    assert np.all(ratio > 0.0) and ratio[1:].min() < 0.95 * ratio[1]


def test_validation_and_translator():
    with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
        cfg = yaml.safe_load(fi)
    cfg["terms"]["qle"] = {"active": True, "landau_evolution": True}
    cfg["terms"]["hpe"] = {"active": True}
    from adept._lpse2d_cpp.core.vector_field import SplitStep
    from adept._lpse2d_cpp.helpers import (
        get_density_profile,
        get_derived_quantities,
        get_solver_quantities,
        write_units,
    )

    write_units(cfg)
    cfg = get_derived_quantities(cfg)
    cfg["grid"] = get_solver_quantities(cfg)
    cfg["grid"]["background_density"] = get_density_profile(cfg)
    with pytest.raises(ValueError, match="one of them"):
        SplitStep(cfg)

    from adept._lpse2d_cpp.lpse_deck import parse_parms, translate_parms

    if deck_path("test_029") is None:
        pytest.skip("no LPSE decks present")
    parms = parse_parms(deck_path("test_029"))
    cfg, report = translate_parms(parms, run="test_029")
    qle = cfg["terms"]["qle"]
    assert qle["active"] and qle["landau_evolution"] and qle["nv"] == 96 and qle["v_max"] == 0.5
    assert qle["t_start"] == 1.5 and qle["thermalization_probability"] == [1.0, 0.1]
    assert not any("qle" in u for u in report["unsupported"])


def test_dissipation_diagnostic_follows_the_evolved_qle_rate():
    """With terms.qle.landau_evolution (HPE off) the EPW solver applies the state's gamma_L, which can be
    negative; epw_dissipation must follow it (PR #387 review), signed: prefactor * factor *
    sum_k L_k k^2 |phi_k|^2 / (nx ny^2), L = (1 - exp(-2 (gamma_L + nu_coll) dt)) / dt, for two different
    mixed-sign rate arrays (uniform box: constant total-to-electric factor). Before the fix the series
    used the static analytic rate. rtol 1e-12, fixed before the run."""
    from adept._lpse2d_cpp.core.qle import load_qle_state
    from adept._lpse2d_cpp.helpers import (
        get_default_save_func,
        get_density_profile,
        get_derived_quantities,
        get_save_quantities,
        get_solver_quantities,
        write_units,
    )

    with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
        raw = deepcopy(yaml.safe_load(fi))
    raw["density"] = {"basis": "uniform", "val": 0.22}
    raw["grid"].update(
        {"ymax": "0.02um", "ymin": "-0.02um", "xmax": "12.8um", "dx": "0.05um", "tmax": "10fs", "dt": "1fs"}
    )
    raw["terms"]["qle"] = {"active": True, "nv": 121, "v_max": 0.4, "landau_evolution": True}
    raw["terms"]["epw"]["damping"]["landau_form"] = "lpse"
    write_units(raw)
    cfg = get_derived_quantities(raw)
    cfg["grid"] = get_solver_quantities(cfg)
    cfg["grid"]["background_density"] = get_density_profile(cfg)
    cfg = get_save_quantities(cfg)
    assert not cfg["terms"].get("hpe", {}).get("active", False)
    grid, d = cfg["grid"], cfg["units"]["derived"]
    nx, ny, dt = grid["nx"], grid["ny"], grid["dt"]
    rng = np.random.default_rng(31)
    phi_k = (
        1e-3 * (rng.normal(size=(nx, ny)) + 1j * rng.normal(size=(nx, ny))) * np.asarray(grid["low_pass_filter_grid"])
    )
    zeros = jnp.zeros((nx, ny, 2), dtype=jnp.complex128).view(jnp.float64)
    save = get_default_save_func(cfg)["func"]
    k_sq = np.asarray(grid["kx"])[:, None] ** 2 + np.asarray(grid["ky"])[None, :] ** 2
    factor = 2.0 * cfg["units"]["envelope density"] / np.asarray(grid["background_density"])
    assert np.ptp(factor) == 0.0
    prefactor = 0.25 * grid["dx"] * d["x_norm"] * d["e_norm"] ** 2
    for scale in (20.0, -35.0):
        gamma = scale * rng.normal(size=(nx, ny))
        state = {k: jnp.asarray(v) for k, v in load_qle_state(cfg).items()}
        state.update(
            {"gamma_L": jnp.asarray(gamma), "epw": jnp.asarray(phi_k).view(jnp.float64), "E0": zeros, "E1": zeros}
        )
        got = float(save(0.0, state, None)["epw_dissipation"])
        loss = (1.0 - np.exp(-2.0 * (gamma + d.get("nu_coll", 0.0) * (k_sq > 0)) * dt)) / dt
        assert np.sum(loss * k_sq * np.abs(phi_k) ** 2 * (loss < 0)) < 0.0  # gain modes present
        want = prefactor * float(factor.flat[0]) * np.sum(loss * k_sq * np.abs(phi_k) ** 2) / (nx * ny**2)
        assert got == pytest.approx(want, rel=1e-12)


def test_qle_rate_is_saved_on_an_interpolated_save_grid(tmp_path):
    """With save.fields.x / y (a save grid coarser than the simulation grid, PR #388) the quasilinear
    VDF and gamma_L are saved verbatim and gamma_L enters the k-fields at the save grid's k modes, the
    simulation-grid modes of the same integer frequency (exact); before, the coarse k axes did not
    match the full-grid gamma_L and the k-fields could not be built."""
    from adept._lpse2d_cpp.core.qle import load_qle_state
    from adept._lpse2d_cpp.helpers import get_save_quantities, make_field_xarrays

    cfg = _cfg()
    cfg["save"]["fields"]["x"] = {"dx": "0.08um"}
    cfg["save"]["fields"]["y"] = {"dy": "0.04um"}
    cfg = get_save_quantities(cfg)
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    nx_save = cfg["save"]["fields"]["x"]["ax"].size
    assert nx_save < nx
    rng = np.random.default_rng(37)
    gamma = rng.normal(size=(nx, ny))
    zeros = jnp.zeros((nx, ny, 2), dtype=jnp.complex128).view(jnp.float64)
    state = {k: jnp.asarray(v) for k, v in load_qle_state(cfg).items()}
    state.update(
        {
            "gamma_L": jnp.asarray(gamma),
            "epw": jnp.zeros((nx, ny), dtype=jnp.complex128).view(jnp.float64),
            "E0": zeros,
            "E1": zeros,
        }
    )
    saved = cfg["save"]["fields"]["func"](0.0, state, None)
    np.testing.assert_array_equal(np.asarray(saved["gamma_L"]), gamma)
    saved = {k: np.asarray(v)[None] for k, v in saved.items()}
    (tmp_path / "binary").mkdir()
    kfields, _ = make_field_xarrays(cfg, np.array([0.0]), saved, str(tmp_path))
    m_save = np.round(np.fft.fftfreq(nx_save) * nx_save).astype(int)
    want = gamma[m_save % nx][:, [0]]
    np.testing.assert_array_equal(np.asarray(kfields["gamma_L"].values)[0], np.fft.fftshift(want, axes=(0, 1)))


def test_implicit_oblique_diffusion_residual_and_adjoint():
    import jax

    from adept._lpse2d_cpp.core.qle import QuasilinearEvolution

    cfg = _cfg("1.6um", nv=41, solver="implicit")
    qle = QuasilinearEvolution(cfg)
    line, _, _, _ = _line(cfg, 0.2, 1e-11)
    phi = jnp.roll(line, 6, axis=1)
    tensor = qle.diffusion_tensor(phi, qle.coupling(qle.f0))
    assert jnp.max(jnp.abs(tensor[..., 2])) > 0
    dt = 4 * qle.dv**2 / jnp.max(tensor)

    # Independent probes exercise the transpose even when the Maxwellian is nearly flat.
    rng = np.random.default_rng(378)
    rhs, direction, probe = jnp.asarray(rng.normal(size=(3, *qle.f0.shape)))

    @jax.jit
    def solve(f):
        return qle._implicit_step(f, tensor, dt)

    result = solve(rhs)
    residual = result - dt * qle._flux_increment(result, tensor) - rhs
    assert jnp.linalg.norm(residual) < 1e-9 * jnp.linalg.norm(rhs)

    def objective(a):
        return jnp.sum(probe * solve(rhs + a * direction))

    h = 1e-3
    fd = (objective(h) - objective(-h)) / (2 * h)
    assert float(jax.grad(objective)(0.0)) == pytest.approx(float(fd), rel=1e-6)
