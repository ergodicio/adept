"""The combined TPD + SRS solver (terms.epw.solver: combined, LPSE lw.solver = combined).

- With the sources off, the longitudinal part of the combined field evolves exactly
  as the separate spectral EPW solver and the transverse part as the wp0-enveloped
  light propagator.
- The unified source's longitudinal part is the separate solver's TPD source plus SRS
  source (as a potential), and its transverse part is the separate Raman coupling;
  the unified pump depletion is the SRS depletion plus the TPD depletion. All of these
  are algebraic identities at envelope density n_c/4, checked on random band-limited
  fields.
- Config validation follows LPSE (TPD and SRS both on or both off).
"""

from copy import deepcopy

import numpy as np
import pytest
import yaml
from jax import numpy as jnp


def _finish(cfg):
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
    return cfg


def _cfg(*, solver="combined", sources=True, density=0.2, pump_depletion=False, periodic=True, noise=False, **extra):
    with open("tests/test_lpse2d_cpp/configs/tpd.yaml") as fi:
        cfg = yaml.safe_load(fi)
    cfg = deepcopy(cfg)
    cfg["density"] = {"basis": "uniform", "val": density}
    cfg["grid"].update(
        {
            "boundary_width": "0.6um",
            "dt": "1fs",
            "dx": "0.1um",
            "xmax": "6.4um",
            "tmax": "10fs",
            "ymax": "1.6um",
            "ymin": "-1.6um",
            "low_pass_filter": 0.6,
        }
    )
    cfg["terms"]["epw"]["boundary"] = {"x": "periodic" if periodic else "absorbing", "y": "periodic"}
    cfg["terms"]["epw"]["damping"] = {"collisions": False, "landau": True}
    cfg["terms"]["epw"]["density_gradient"] = True
    cfg["terms"]["epw"]["source"].update({"noise": noise, "noise_seed": 1, "tpd": sources, "srs": sources})
    cfg["terms"]["epw"]["solver"] = solver
    cfg["terms"]["light"] = {"solver": "spectral", "pump_depletion": pump_depletion}
    cfg["terms"].update(extra)
    return _finish(cfg)


def _random_phi(cfg, seed, band=None):
    rng = np.random.default_rng(seed)
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    phi_k = rng.normal(size=(nx, ny)) + 1j * rng.normal(size=(nx, ny))
    mask = np.asarray(cfg["grid"]["low_pass_filter_grid"] * cfg["grid"]["zero_mask"])
    if band is not None:
        mask = mask * band
    return jnp.asarray(phi_k * mask)


def _random_transverse(cfg, seed, band=None):
    """Random divergence-free (nx, ny, 2) field on the retained band, in x-space."""
    rng = np.random.default_rng(seed)
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    kx = np.asarray(cfg["grid"]["kx"])[:, None]
    ky = np.asarray(cfg["grid"]["ky"])[None, :]
    k_sq = kx**2 + ky**2
    mask = np.asarray(cfg["grid"]["low_pass_filter_grid"]) * np.where(k_sq > 0, 1.0, 0.0)
    if band is not None:
        mask = mask * band
    a_k = (rng.normal(size=(nx, ny)) + 1j * rng.normal(size=(nx, ny))) * mask
    # transverse in 2-D: E_k = a_k (-ky, kx)/|k|
    k_safe = np.sqrt(np.where(k_sq > 0, k_sq, 1.0))
    ex_k, ey_k = -ky / k_safe * a_k, kx / k_safe * a_k
    return jnp.asarray(np.stack([np.fft.ifft2(ex_k), np.fft.ifft2(ey_k)], axis=-1))


def _field_from_phi(phi_k, cfg):
    kx = jnp.asarray(cfg["grid"]["kx"])[:, None]
    ky = jnp.asarray(cfg["grid"]["ky"])[None, :]
    return jnp.stack([jnp.fft.ifft2(-1j * kx * phi_k), jnp.fft.ifft2(-1j * ky * phi_k)], axis=-1)


def _phi_from_source_field(source, cfg):
    """i k . S_k / k^2 on the band: the potential source equivalent to a field source."""
    kx = jnp.asarray(cfg["grid"]["kx"])[:, None]
    ky = jnp.asarray(cfg["grid"]["ky"])[None, :]
    k_sq = kx**2 + ky**2
    one_over = jnp.where(k_sq > 0, 1.0 / jnp.where(k_sq > 0, k_sq, 1.0), 0.0)
    band = jnp.asarray(cfg["grid"]["low_pass_filter_grid"] * cfg["grid"]["zero_mask"])
    return 1j * (kx * jnp.fft.fft2(source[..., 0]) + ky * jnp.fft.fft2(source[..., 1])) * one_over * band


def test_free_evolution_matches_the_separate_solvers():
    from adept._lpse2d_cpp.core.combined import CombinedSolver
    from adept._lpse2d_cpp.core.epw import SpectralEPWSolver

    cfg = _cfg(sources=False, density=0.23)
    combined = CombinedSolver(cfg)
    epw = SpectralEPWSolver(cfg)
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    phi0 = _random_phi(cfg, 5)
    e_t0 = _random_transverse(cfg, 6)
    E1 = _field_from_phi(phi0, cfg) + e_t0
    E0 = jnp.zeros((nx, ny, 2), dtype=jnp.complex128)
    # the derived potential of the composed field is the longitudinal input
    np.testing.assert_allclose(np.asarray(combined.potential(E1)), np.asarray(phi0), rtol=1e-10, atol=1e-12)

    n_steps = 7
    y = {"E0": E0, "E1": E1, "epw": phi0}
    phi_sep = phi0
    for i in range(n_steps):
        t = i * cfg["grid"]["dt"]
        _, y["E1"], y["epw"] = combined(t, y, {}, lambda tt: E0)
        phi_sep = epw(t, {"epw": phi_sep, "E0": E0, "E1": E0}, None)
    np.testing.assert_allclose(np.asarray(y["epw"]), np.asarray(phi_sep), rtol=1e-9, atol=1e-12 * np.abs(phi_sep).max())

    # transverse part: exact wp0-enveloped light propagation with the density detuning
    derived = cfg["units"]["derived"]
    kx = np.asarray(cfg["grid"]["kx"])[:, None]
    ky = np.asarray(cfg["grid"]["ky"])[None, :]
    k_sq = kx**2 + ky**2
    t_total = n_steps * cfg["grid"]["dt"]
    phase = np.exp(
        -1j * t_total * (derived["wp0"] / 2.0 * (0.23 / 0.25 - 1.0) + derived["c"] ** 2 * k_sq / (2.0 * derived["wp0"]))
    )
    e_t = np.asarray(combined.transverse(y["E1"]))
    for comp in range(2):
        expected = np.fft.ifft2(np.fft.fft2(np.asarray(e_t0)[..., comp]) * phase)
        np.testing.assert_allclose(e_t[..., comp], expected, rtol=1e-9, atol=1e-12 * np.abs(expected).max())


def test_unified_source_is_the_separate_sources_at_quarter_critical():
    """At envelope density 0.25 (w0 = 2 wp0, no carrier mismatch) the unified source
    -i e/(4 me w0) [grad(E0 . E1*) + (1 - w0/wp0) E0 (div E1)*] splits exactly into the
    separate solver's terms: longitudinal part = TPD source (from E1_L) + SRS source (from
    E1_T, whose (n/n_env) factor LPSE's combined source does not carry); transverse part =
    the Raman coupling +i e/(4 me w0) rho* E0 (transverse-projected)."""
    from adept._lpse2d_cpp.core.combined import CombinedSolver, longitudinal_transverse
    from adept._lpse2d_cpp.core.epw import SpectralEPWSolver
    from adept._lpse2d_cpp.core.spectral_light import SpectralRamanLight

    n = 0.2
    cfg = _cfg(density=n)
    combined = CombinedSolver(cfg)
    epw = SpectralEPWSolver(cfg)
    raman = SpectralRamanLight(cfg)
    assert combined.rho_factor == pytest.approx(-1.0) and epw.tpd_rho_factor == pytest.approx(1.0)
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    rng = np.random.default_rng(8)
    # keep the light part inside the separate SRS source's k-filter (1.2 k1) so that filter is a no-op
    band_light = np.asarray(epw.E1_filter[..., 0])
    phi = _random_phi(cfg, 9)
    e_t = _random_transverse(cfg, 10, band=band_light)
    E1 = _field_from_phi(phi, cfg) + e_t
    E0 = jnp.asarray(rng.normal(size=(nx, ny, 2)) + 1j * rng.normal(size=(nx, ny, 2)))
    E0 = jnp.fft.ifft2(jnp.fft.fft2(E0, axes=(0, 1)) * combined.E0_filter[..., None], axes=(0, 1))
    t = 0.3

    source = combined.unified_source(t, E0, E1)
    l_k, t_k = longitudinal_transverse(source, combined.kx, combined.ky, combined.one_over_k_sq)
    (lx_k, ly_k), (tx_k, ty_k) = (l_k[..., 0], l_k[..., 1]), (t_k[..., 0], t_k[..., 1])

    # longitudinal part as a potential source vs TPD (E_L) + SRS (E_T) / (n/n_env)
    phi_source = _phi_from_source_field(source, cfg)
    ex, ey = epw.phi_k_to_e_fields(phi)
    # the separate SRS source is returned unmasked (the next step's band filter removes
    # the out-of-band product content); the unified source is band-limited when built
    band = jnp.asarray(combined.band)
    expected = (epw.calc_tpd_source(t, phi, ex, ey, E0) + epw.calc_srs_source(E0, e_t) / (n / 0.25)) * band
    np.testing.assert_allclose(
        np.asarray(phi_source), np.asarray(expected), rtol=1e-9, atol=1e-11 * np.abs(expected).max()
    )

    # transverse part vs the Raman coupling, transverse-projected
    lap_phi = jnp.fft.ifft2(-epw.k_sq * phi)
    coupling = raman.srs_coeff * jnp.conj(lap_phi)[..., None] * E0
    _, c_k = longitudinal_transverse(coupling, combined.kx, combined.ky, combined.one_over_k_sq)
    cx_k, cy_k = c_k[..., 0], c_k[..., 1]
    band = np.asarray(band)
    np.testing.assert_allclose(
        np.asarray(tx_k) * band, np.asarray(cx_k) * band, rtol=1e-9, atol=1e-11 * np.abs(cx_k).max()
    )
    np.testing.assert_allclose(
        np.asarray(ty_k) * band, np.asarray(cy_k) * band, rtol=1e-9, atol=1e-11 * np.abs(cy_k).max()
    )


def test_unified_depletion_is_srs_plus_tpd_depletion_at_quarter_critical():
    from adept._lpse2d_cpp.core.combined import CombinedSolver
    from adept._lpse2d_cpp.core.spectral_light import SpectralCoupledLight

    cfg = _cfg(density=0.2, pump_depletion=True, periodic=False)
    combined = CombinedSolver(cfg)
    separate = SpectralCoupledLight(cfg)
    assert combined.w1 == pytest.approx(combined.w0 / 2.0)
    phi = _random_phi(cfg, 11)
    e_t = _random_transverse(cfg, 12)
    E1 = _field_from_phi(phi, cfg) + e_t
    t = 0.2
    unified = combined.unified_depletion(t, E1)
    # LPSE's combined path takes no transverse part (LightSolver.cpp:4325), so the identity is with
    # the unprojected separate terms: E1 div E1 = E_T div E_L (SRS) + E_L div E_L (TPD)
    lap_phi = jnp.fft.ifft2(-combined.k_sq * phi)
    srs_dep = separate.srs_depletion_coeff0 * lap_phi[..., None] * e_t
    separate.tpd_projection = False
    separate.tpd_band = None  # the combined path forms E1 div E1 in x-space, unmasked (LightSolver.cpp:4256-4265)
    expected = srs_dep + separate.calc_tpd_depletion(t, phi)
    np.testing.assert_allclose(
        np.asarray(unified), np.asarray(expected), rtol=1e-9, atol=1e-11 * np.abs(expected).max()
    )


def test_combined_configuration_is_validated_like_lpse():
    with pytest.raises(ValueError, match="both on or both off"):
        cfg = _cfg(sources=False)
        cfg["terms"]["epw"]["source"]["srs"] = True
        from adept._lpse2d_cpp.core.combined import CombinedSolver

        CombinedSolver(cfg)
    with pytest.raises(ValueError, match="both on or both off"):
        with open("tests/test_lpse2d_cpp/configs/tpd.yaml") as fi:
            raw = yaml.safe_load(fi)
        raw["terms"]["epw"]["solver"] = "combined"
        raw["terms"]["light"] = {"solver": "spectral"}
        raw["terms"]["epw"]["source"].update({"tpd": True, "srs": False})
        _finish(raw)
    # FD light with the combined solver is LPSE's FD combined path (core/fd_combined.py, A15), which
    # evolves the pump; with a prescribed pump it is refused
    with pytest.raises(ValueError, match="pump_depletion"):
        with open("tests/test_lpse2d_cpp/configs/tpd.yaml") as fi:
            raw = yaml.safe_load(fi)
        raw["terms"]["epw"]["solver"] = "combined"
        raw["terms"]["epw"]["source"].update({"tpd": True, "srs": True})
        raw["terms"]["light"] = {"solver": "fd"}
        _finish(raw)


def test_combined_split_step_runs_with_pump_depletion_iaw_noise_and_reports_transverse_light():
    from adept._lpse2d_cpp.core.vector_field import SplitStep
    from adept._lpse2d_cpp.helpers import get_default_save_func, get_save_quantities

    cfg = _cfg(
        density=0.22,
        pump_depletion=True,
        periodic=False,
        noise=True,
        iaw={"active": True, "solver": "spectral", "damping": {"landau": 0.0}},
    )
    # the full-grid field save (tpd.yaml's 0.08 um save spacing is finer than this 0.1 um grid, which
    # the interpolated save refuses since PR #388)
    cfg["save"]["fields"].pop("x", None)
    cfg["save"]["fields"].pop("y", None)
    cfg = get_save_quantities(cfg)
    step = SplitStep(cfg)
    assert step.epw_solver == "combined"
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    state = {
        "epw": jnp.zeros((nx, ny), dtype=jnp.complex128).view(jnp.float64),
        "E0": jnp.zeros((nx, ny, 2), dtype=jnp.complex128).view(jnp.float64),
        "E1": jnp.zeros((nx, ny, 2), dtype=jnp.complex128).view(jnp.float64),
        "iaw_density": jnp.zeros((nx, ny)),
        "iaw_velocity_divergence": jnp.zeros((nx, ny)),
    }
    pump_args = {
        **cfg["drivers"]["E0"]["derived"],
        "delta_omega": jnp.zeros(1),
        "intensities": jnp.ones((1, ny)),
        "phases": jnp.zeros((1, ny)),
    }
    for i in range(6):
        state = step(jnp.asarray(i * cfg["grid"]["dt"]), dict(state), {"drivers": {"E0": pump_args}})
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in state.values())
    E1 = state["E1"].view(jnp.complex128)
    assert float(jnp.max(jnp.abs(E1))) > 0.0  # noise seeded the longitudinal part
    # the derived potential equals i k . E1_k / k^2
    np.testing.assert_allclose(
        np.asarray(state["epw"].view(jnp.complex128)), np.asarray(step.combined.potential(E1)), rtol=1e-12, atol=0
    )
    out = get_default_save_func(cfg)["func"](0.0, state, None)
    assert "e1_sq" in out and bool(jnp.isfinite(out["e1_sq"]))
    # the pump has started to fill the box
    assert float(jnp.max(jnp.abs(state["E0"].view(jnp.complex128)))) > 0.0


def test_separate_solver_refuses_tpd_with_srs():
    """Plan 2 N.4: LPSE's refusal ('Must use lw.solver=combined when both SRS and TPD are
    enabled') is now an error rather than a warning."""
    import pytest
    import yaml

    from adept._lpse2d_cpp.helpers import get_derived_quantities, write_units

    with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
        cfg = yaml.safe_load(fi)
    cfg["terms"]["epw"]["source"].update({"tpd": True, "srs": True})
    write_units(cfg)
    with pytest.raises(ValueError, match="combined"):
        get_derived_quantities(cfg)


# ---- LPSE's combined-mode damping, noise and depletion (C++-convention pass, Phase 0) -------------
# Tolerances fixed before the runs: exact identities 1e-12; the noise steady state is averaged
# over ~2000 modes x 150 samples, so the n_sub-independence ratio is set at 15 %.


def _combined_raw(**light):
    with open("tests/test_lpse2d_cpp/configs/tpd.yaml") as fi:
        cfg = deepcopy(yaml.safe_load(fi))
    cfg["density"] = {"basis": "uniform", "val": 0.22}
    cfg["grid"].update(
        {
            "boundary_width": "0.6um",
            "dt": "1fs",
            "dx": "0.1um",
            "xmax": "6.4um",
            "tmax": "10fs",
            "ymax": "1.6um",
            "ymin": "-1.6um",
            "low_pass_filter": 0.6,
        }
    )
    cfg["terms"]["epw"]["boundary"] = {"x": "periodic", "y": "periodic"}
    cfg["terms"]["epw"]["damping"] = {"collisions": False, "landau": True}
    cfg["terms"]["epw"]["source"].update({"noise": False, "tpd": False, "srs": False})
    cfg["terms"]["epw"]["solver"] = "combined"
    cfg["terms"]["light"] = {"solver": "spectral", "pump_depletion": False, **light}
    return cfg


def _prescribed_cfg(*, mass=12, charge=6, stride=1, interpolate=True, active=True, absorption=False, damped=False):
    raw = _combined_raw(raman_absorption=absorption, interpolate_sources=interpolate)
    raw["units"].pop("atomic number")
    raw["units"].update({"mass number": mass, "ionization state": charge, "reference electron temperature": "4keV"})
    raw["grid"]["light_substeps"] = 2
    raw["terms"]["epw"]["source"].update(tpd=True, srs=True)
    raw["terms"]["epw"]["damping"] = {
        "landau": damped,
        "collisions": damped,
        "combined_collisions": "longitudinal" if damped else "raman",
    }
    raw["terms"]["iaw"] = {
        "active": active,
        "solver": "spectral",
        "stride": stride,
        "damping": {"landau_form": "full"},
    }
    return _finish(raw)


def test_prescribed_ion_species_and_legacy_mass():
    from adept._lpse2d_cpp.core.vector_field import SplitStep
    from adept._lpse2d_cpp.lpse_deck import ZakUnits

    cfg = _prescribed_cfg()
    carbon = SplitStep(cfg).iaw
    heavy = SplitStep(_prescribed_cfg(mass=40)).iaw
    partial = SplitStep(_prescribed_cfg(charge=3.5)).iaw
    assert carbon.cs == pytest.approx(0.464264176)
    assert carbon.cs / heavy.cs == pytest.approx(np.sqrt(40 / 12))
    assert carbon.ponderomotive_prefactor / heavy.ponderomotive_prefactor == pytest.approx(40 / 12)
    assert partial.cs / carbon.cs == pytest.approx(np.sqrt((3.5 * 4 + 3) / (6 * 4 + 3)))
    assert partial.ponderomotive_prefactor / carbon.ponderomotive_prefactor == pytest.approx(3.5 / 6)
    legacy = _combined_raw()
    legacy["units"].update({"atomic number": 12, "reference electron temperature": "4keV"})
    assert ZakUnits.from_cfg(legacy).big_m == ZakUnits.from_cfg(cfg).big_m
    assert _finish(legacy)["units"]["derived"]["mi"] == cfg["units"]["derived"]["mi"]


@pytest.mark.parametrize("key", ["mass number", "ionization state"])
@pytest.mark.parametrize("value", [0, -1, np.inf, np.nan, True])
def test_ion_species_requires_positive_finite_parameters(key, value):
    raw = _combined_raw()
    del raw["units"]["atomic number"]
    raw["units"].update({"mass number": 12, key: value})
    with pytest.raises(ValueError, match=key):
        _finish(raw)


def test_ambiguous_mass_rejected():
    raw = _combined_raw()
    raw["units"]["mass number"] = 12
    with pytest.raises(ValueError, match="only one ion mass"):
        _finish(raw)


@pytest.mark.parametrize(
    "active,stride,interpolate", [(False, 1, True), (True, 1, True), (True, 3, True), (True, 3, False)]
)
def test_prescribed_ion_scan_and_adjoint(active, stride, interpolate):
    import jax

    from adept._lpse2d_cpp.core.vector_field import SplitStep

    cfg = _prescribed_cfg(active=active, stride=stride, interpolate=interpolate, absorption=2.0)
    step = SplitStep(cfg)
    scale = cfg["units"]["derived"]["E0_source"]
    field = (_random_transverse(cfg, 1) + _field_from_phi(_random_phi(cfg, 2), cfg)) * scale
    pump = _random_transverse(cfg, 3) * (50 * scale)

    def rollout(amplitude, xy):
        def layout(a):
            return jnp.moveaxis(a, -1, 0) if xy else jnp.pad(a, ((0, 0), (0, 0), (0, 1)))

        def laser(t):
            return layout(pump * amplitude * (1.0 + 10 * t) * jnp.exp(5j * t))

        def advance(y, i):
            return step.advance_prescribed(i * step.dt, y, laser, xy=xy, checkpoint_substeps=xy), None

        initial = step.initial_prescribed_state(layout(field))
        if active:
            # Ensure a resolvable density-dependent phase and absorption even in a short scan.
            initial["iaw_density"] = (
                0.02 * jnp.cos(step.combined.kx[2] * step.combined.x[:, None]) + initial["iaw_density"]
            )
        final, _ = jax.lax.scan(advance, initial, jnp.arange(5))
        e = jnp.moveaxis(final["E1"], 0, -1) if xy else final["E1"][..., :2]
        return jnp.sum(abs(e / scale) ** 2), {**final, "E1": e / scale}

    run = jax.jit(jax.value_and_grad(rollout, has_aux=True), static_argnums=1)
    (_, xyz), grad = run(1.0, False)
    (_, xy), xy_grad = run(1.0, True)
    assert set(xy) == set(xyz)
    assert ("iaw_density_old" in xy) == (stride > 1)
    assert ("iaw_density" in xy) == active
    for key in xy:
        np.testing.assert_allclose(xy[key], xyz[key], atol=1e-12, rtol=1e-10)
    assert abs(grad) > 1e-10
    np.testing.assert_allclose(xy_grad, grad, rtol=1e-9, atol=1e-12)


def test_prescribed_mobile_xy_matches_native_damped_step():
    """Compare with the packed solver, including an ion step spanning two EPW steps."""
    from adept._lpse2d_cpp.core.vector_field import SplitStep

    cfg = _prescribed_cfg(stride=2, damped=True)
    step = SplitStep(cfg)
    assert step.combined.epw_damping.collisions_per_ps > 0
    assert step.combined.landau_enabled
    scale = cfg["units"]["derived"]["E0_source"]
    field = scale * _field_from_phi(_random_phi(cfg, 3), cfg)
    pump = 50 * scale * _random_transverse(cfg, 7)
    xy = step.initial_prescribed_state(jnp.moveaxis(field, -1, 0))
    full = {k: v for k, v in xy.items() if k.startswith("iaw_")}
    pad = ((0, 0), (0, 0), (0, 1))
    full["E0"] = jnp.pad(pump, pad).view(jnp.float64)
    full["E1"] = jnp.pad(field, pad).view(jnp.float64)
    full["epw"] = jnp.zeros(field.shape[:2], dtype=jnp.complex128).view(jnp.float64)
    for i in range(5):
        t = i * step.dt
        full = step(t, full, {"drivers": {}})
        xy = step.advance_prescribed(t, xy, lambda _: jnp.moveaxis(pump, -1, 0), xy=True)
        expected = full["E1"].view(jnp.complex128)[..., :2]
        np.testing.assert_allclose(jnp.moveaxis(xy["E1"], 0, -1) / scale, expected / scale, atol=1e-13, rtol=1e-10)
        for key in ("iaw_density", "iaw_density_old", "iaw_velocity_divergence"):
            np.testing.assert_allclose(xy[key], full[key], atol=1e-19, rtol=1e-10)
    assert jnp.max(abs(xy["iaw_density"])) > 0


def test_mobile_noise_cutoff_between_substeps():
    from adept._lpse2d_cpp.core.vector_field import SplitStep

    cfg = _prescribed_cfg(damped=True)
    cfg["terms"]["epw"]["source"].update(noise=True, noise_model="flat", noise_seed=73, noise_amplitude=1e-9)
    step = SplitStep(cfg)
    grid = (step.combined.nx, step.combined.ny)
    fields = []
    for xy in (False, True):
        zero = jnp.zeros((2, *grid) if xy else (*grid, 3), dtype=jnp.complex128)
        initial = step.initial_prescribed_state(zero)
        out = step.advance_prescribed(0.0, initial, lambda _, z=zero: z, xy=xy, noise_stop_ps=step.combined.dt_l)
        fields.append(jnp.moveaxis(out["E1"], 0, -1) if xy else out["E1"][..., :2])
        off = step.advance_prescribed(0.0, initial, lambda _, z=zero: z, xy=xy, noise_stop_ps=0.0)
        np.testing.assert_array_equal(off["E1"], zero)
    assert jnp.max(abs(fields[0])) > 0
    np.testing.assert_allclose(*fields, atol=1e-22, rtol=1e-10)


def test_prescribed_ion_drive_and_feedback_gradient():
    """Isolate pump -> ion sound -> Raman sideband with the direct SRS/TPD source disabled."""
    import jax

    from adept._lpse2d_cpp.core.vector_field import SplitStep

    cfg = _prescribed_cfg()
    cfg["terms"]["epw"]["source"].update(tpd=False, srs=False)
    step = SplitStep(cfg)
    s = step.combined
    k = float(s.kx[8])
    mode = jnp.cos(k * s.x[:, None]) * jnp.ones_like(s.k_sq)
    scale = cfg["units"]["derived"]["E0_source"]
    unit_z = jnp.zeros((*mode.shape, 3), dtype=jnp.complex128).at[..., 2].set(1)

    def sideband(depth):
        def pump(t):
            return scale * jnp.sqrt(1 + depth * mode)[..., None] * unit_z

        first = step.advance_prescribed(0.0, step.initial_prescribed_state(scale * unit_z), pump)
        second = step.advance_prescribed(s.dt, first, pump)
        return 2 * jnp.mean(mode * second["E1"][..., 2]) / scale

    # The two midpoint phases see 1/4 and 3/4 of the second step density.
    # Their sidebands propagate for two and one light substeps respectively.
    kick = s.dt * k**2 * step.iaw.ponderomotive_prefactor * (scale / s.w0) ** 2
    dn = kick * step.iaw.p_nw[8, 0]
    phase = jnp.exp(-0.5j * s.c**2 * k**2 * s.dt_l / s.wp0)
    ramp = 0.22 / cfg["units"]["envelope density"]
    background = jnp.exp(-0.5j * s.wp0 * 2 * s.dt * (ramp - 1))
    expected = -0.5j * s.wp0 * s.dt_l * ramp * dn * (0.25 * phase**2 + 0.75 * phase) * background
    _, tangent = jax.jvp(sideband, (0.0,), (1.0,))
    assert abs(expected) > 0
    np.testing.assert_allclose(tangent, expected, rtol=1e-11, atol=0)


def test_combined_field_damps_with_the_raman_absorption_not_the_epw_collisions():
    """LightSolver::calculateScatteringPotential (Raman class): exp(-nu_R dt (n/n_env)^2) with
    raman.evolution.absorption; lw.collisionalDampingRate plays no part in combined mode."""
    from adept._lpse2d_cpp.core.combined import CombinedSolver

    raw = _combined_raw(raman_absorption=2.0, absorption=False)
    raw["terms"]["epw"]["damping"]["collisions"] = 5.0
    solver = CombinedSolver(_finish(raw))
    n_ratio = np.asarray(solver.n_over_env)
    np.testing.assert_allclose(np.asarray(solver.collisional), np.exp(-2.0 * solver.dt_l * n_ratio**2), rtol=1e-12)
    raw = _combined_raw(raman_absorption=False)
    raw["terms"]["epw"]["damping"]["collisions"] = 5.0
    np.testing.assert_allclose(np.asarray(CombinedSolver(_finish(raw)).collisional), 1.0, rtol=0, atol=0)


def test_combined_noise_steady_state_is_independent_of_the_light_substeps():
    """LwSolver::addNoise_combinedSolver_spectral(dt) is called once per light step with that dt: the
    fluctuation-dissipation steady state cannot depend on the sub-step count (the kick built for
    the EPW step and applied every sub-step gave n_sub times the power)."""
    import jax

    from adept._lpse2d_cpp.core.combined import CombinedSolver

    energies = {}
    for n_sub in (2, 8):
        raw = _combined_raw(raman_absorption=20.0)
        raw["grid"]["light_substeps"] = n_sub
        raw["terms"]["epw"]["source"].update({"noise": True, "noise_model": "thermal", "noise_seed": 3})
        cfg = _finish(raw)
        solver = CombinedSolver(cfg)
        assert solver.n_sub == n_sub
        nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
        y = {"E0": jnp.zeros((nx, ny, 3), complex), "E1": jnp.zeros((nx, ny, 3), complex)}
        step = jax.jit(lambda t, y, solver=solver: solver(t, y, {}, E0_fn=lambda t: y["E0"]))
        samples = []
        for i in range(450):
            E0, E1, _ = step(i * cfg["grid"]["dt"], y)
            y = {"E0": E0, "E1": E1}
            if i >= 300:
                samples.append(float(jnp.sum(jnp.abs(E1) ** 2)))
        energies[n_sub] = np.mean(samples)
    assert energies[8] / energies[2] == pytest.approx(1.0, rel=0.15)


def test_combined_pump_depletion_is_not_projected():
    """LightSolver.cpp:4325 takes the transverse part of source terms only outside combined mode."""
    from adept._lpse2d_cpp.core.combined import CombinedSolver
    from adept._lpse2d_cpp.core.vector import fft2c, k_dot

    raw = _combined_raw(pump_depletion=True, tpd_projection=True)
    raw["terms"]["epw"]["source"].update({"tpd": True, "srs": True})
    raw["terms"]["epw"]["boundary"] = {"x": "absorbing", "y": "periodic"}
    cfg = _finish(raw)
    solver = CombinedSolver(cfg)
    rng = np.random.default_rng(5)
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    E1 = jnp.asarray(rng.normal(size=(nx, ny, 3)) + 1j * rng.normal(size=(nx, ny, 3)))
    rho = jnp.fft.ifft2(1j * k_dot(fft2c(E1), solver.kx, solver.ky) * solver.band)
    expected = solver.depletion_coeff * jnp.exp(1j * solver.delta_w * 0.3) * E1 * rho[..., None]
    np.testing.assert_allclose(np.asarray(solver.unified_depletion(0.3, E1)), np.asarray(expected), rtol=1e-12)


def test_combined_pump_keeps_the_light_band_for_both_parts():
    """The evolved pump is LPSE's laser class (LightSolver::evolveSpectral, LightSolver.cpp:3689-3741):
    on its band -- the anti-aliased band, not lw.maxWavenumber, which caps only the combined field --
    the transverse part is propagated and the longitudinal part kept; every k > 0 component outside
    it is zeroed, the longitudinal part included; k = 0 passes unchanged (physics review 2026-11-16,
    B23). Reference: the L/T split and the propagator written out in numpy on a random 3-component
    field; rtol / atol 1e-12 of the field's scale. The old step kept the longitudinal part
    everywhere and cut the transverse part at the EPW cap."""
    from adept._lpse2d_cpp.core.combined import CombinedSolver

    raw = _combined_raw(pump_depletion=True)
    raw["terms"]["epw"]["boundary"] = {"x": "absorbing", "y": "periodic"}
    raw["terms"]["epw"]["max_wavenumber"] = 0.8
    cfg = _finish(raw)
    solver = CombinedSolver(cfg)
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    rng = np.random.default_rng(17)
    E0 = rng.normal(size=(nx, ny, 3)) + 1j * rng.normal(size=(nx, ny, 3))
    got = np.fft.fft2(np.asarray(solver.propagate_pump(jnp.asarray(E0))), axes=(0, 1))

    d = cfg["units"]["derived"]
    kx = np.asarray(cfg["grid"]["kx"])[:, None]
    ky = np.asarray(cfg["grid"]["ky"])[None, :]
    k_sq = np.broadcast_to(kx**2 + ky**2, (nx, ny))
    e_k = np.fft.fft2(E0, axes=(0, 1))
    k_dot_e = kx * e_k[..., 0] + ky * e_k[..., 1]
    inv = np.where(k_sq > 0, 1.0 / np.where(k_sq > 0, k_sq, 1.0), 0.0)
    long_k = np.stack([kx * k_dot_e * inv, ky * k_dot_e * inv, np.zeros_like(k_dot_e)], axis=-1)
    prop = np.exp(-1j * solver.dt_l * d["c"] ** 2 / (2.0 * d["w0"]) * k_sq)[..., None]
    want = long_k + prop * (e_k - long_k)
    anti_aliased = np.asarray(cfg["grid"]["light_low_pass_filter_grid"]) > 0
    in_band = anti_aliased & (k_sq > 0)
    above_epw_cap = in_band & (np.sqrt(k_sq) >= 0.8 * d["w0"] / d["c"])
    outside = ~anti_aliased
    assert above_epw_cap.sum() > 10 and outside.sum() > 10
    scale = np.abs(e_k).max()
    np.testing.assert_allclose(got[in_band], want[in_band], rtol=1e-12, atol=1e-12 * scale)
    assert np.abs(got[outside]).max() < 1e-12 * scale
    np.testing.assert_allclose(got[0, 0], e_k[0, 0], rtol=1e-12)


def test_combined_solver_applies_the_quasilinear_landau_rate():
    """With qle.landau_evolution the state's gamma_L is the EPW damping in combined mode too."""
    from adept._lpse2d_cpp.core.combined import CombinedSolver

    raw = _combined_raw()
    raw["terms"]["qle"] = {"active": True, "landau_evolution": True}
    cfg = _finish(raw)
    solver = CombinedSolver(cfg)
    assert solver.evolved_landau
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    E1 = _field_from_phi(_random_phi(cfg, 7), cfg)
    E1 = jnp.concatenate([E1, jnp.zeros((nx, ny, 1), complex)], axis=-1)
    y = {"E0": jnp.zeros((nx, ny, 3), complex), "E1": E1, "gamma_L": jnp.full((nx, ny), 1.0e6)}
    _, E1_new, _ = solver(0.0, y, {}, E0_fn=lambda t: y["E0"])
    assert float(jnp.max(jnp.abs(E1_new))) < 1e-6 * float(jnp.max(jnp.abs(E1)))


def test_translator_maps_laser_and_raman_absorption_separately(tmp_path):
    from adept._lpse2d_cpp.lpse_deck import parse_parms, translate_parms

    deck = tmp_path / "lpse.parms"
    deck.write_text(
        "grid.sizes = 20 10;\ngrid.nodes = 200 100;\nsimulation.time.end = 1;\nlaser.enable = true;\n"
        "laser.nBeams = 1;\nlaser.1.intensity = 1e15;\nlaser.evolution.absorption = 0;\n"
        "raman.evolution.absorption = 1;\n"
    )
    cfg, _ = translate_parms(parse_parms(deck), run="x")
    assert cfg["terms"]["light"]["absorption"] is False and cfg["terms"]["light"]["raman_absorption"] == 1.0


def test_combined_iaw_drive_is_the_whole_field_at_wp0():
    """Inventory A14: LPSE drives the IAW of a combined run with the Raman class's |E1|^2 at its carrier
    wpe -- the whole field, EPW and Raman light with their cross term -- and no separate EPW term
    (IawSolver.cpp:211-217, LightSolver.cpp:2405-2420). Tolerance 1e-12 of the drive, fixed in advance (the
    same arithmetic); the former split (Raman light at w1, EPW at wp0, no cross term) differs by exactly
    the transverse part's carrier change and the L-T cross term."""
    from adept._lpse2d_cpp.core.iaw import IonAcousticWave

    cfg = _cfg(iaw={"active": True, "solver": "spectral", "damping": {"landau": 0.0}})
    iaw = IonAcousticWave(cfg)
    phi = _random_phi(cfg, 1)
    longitudinal = _field_from_phi(phi, cfg)
    transverse = _random_transverse(cfg, 2)
    E1 = longitudinal + transverse
    E0 = jnp.zeros_like(E1)
    got = np.asarray(iaw.ponderomotive_drive(phi, E0, E1))
    want = np.asarray(
        iaw.ponderomotive_prefactor * jnp.sum(jnp.abs(E1) ** 2, axis=-1) / iaw.wp0**2 * iaw.source_mask_sq
    )
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)
    # what the former split (Raman light at w1, EPW at wp0) left out: the carrier of the transverse part
    # and the L-T cross term, exactly (round-off tolerance, as above)
    pre = iaw.ponderomotive_prefactor * iaw.source_mask_sq
    t_sq = jnp.sum(jnp.abs(transverse) ** 2, axis=-1)
    cross = 2.0 * jnp.real(jnp.sum(longitudinal * jnp.conj(transverse), axis=-1))
    split = pre * (jnp.sum(jnp.abs(longitudinal) ** 2, axis=-1) / iaw.wp0**2 + t_sq / iaw.w1**2)
    missing = pre * (t_sq * (1.0 / iaw.w1**2 - 1.0 / iaw.wp0**2) - cross / iaw.wp0**2)
    np.testing.assert_allclose(np.asarray(split) - got, np.asarray(missing), rtol=0, atol=1e-12 * np.max(np.abs(got)))
    assert np.max(np.abs(np.asarray(missing))) > 1e-3 * np.max(np.abs(got))


def test_combined_propagator_keeps_the_k0_mode():
    """LPSE's LightSolver::evolveSpectral zeroes only the k > 0 modes outside the band and leaves
    k = 0 untouched ("zeroing out the k=0 component causes problems when trying to simulate
    absolute SRS with spectral light"): the uniform part of E1 evolves with the x-space detuning
    alone, and the pump's k = 0 mode passes its propagator unchanged."""
    from adept._lpse2d_cpp.core.combined import CombinedSolver

    density = 0.23
    cfg = _cfg(sources=False, density=density)
    combined = CombinedSolver(cfg)
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    uniform = jnp.asarray([0.3 + 0.1j, -0.2 + 0.4j])
    E1 = jnp.ones((nx, ny, 2), dtype=jnp.complex128) * uniform + _random_transverse(cfg, 6)
    E0 = jnp.zeros((nx, ny, 2), dtype=jnp.complex128)

    n_steps = 7
    y = {"E0": E0, "E1": E1, "epw": jnp.zeros((nx, ny), dtype=jnp.complex128)}
    for i in range(n_steps):
        _, y["E1"], y["epw"] = combined(i * cfg["grid"]["dt"], y, {}, lambda tt: E0)

    wp0 = cfg["units"]["derived"]["wp0"]
    phase = np.exp(-1j * n_steps * cfg["grid"]["dt"] * wp0 / 2.0 * (density / 0.25 - 1.0))
    np.testing.assert_allclose(
        np.asarray(jnp.mean(y["E1"], axis=(0, 1))), np.asarray(uniform) * phase, rtol=1e-10, atol=0
    )

    raw = _combined_raw(pump_depletion=True)
    raw["terms"]["epw"]["boundary"] = {"x": "absorbing", "y": "periodic"}
    pumped = CombinedSolver(_finish(raw))
    assert complex(pumped.prop0[0, 0]) == 1.0
    assert complex(pumped.prop_T[0, 0]) == 1.0


# ---- noise kick at the light sub-step (PR #372 review, merged) ------------------------------------
# Tolerances fixed before the runs: the steady state is a mean over ~700 retained modes x 150
# correlated samples, so the n_sub-independence ratio and the agreement with the analytic random-walk
# level of diagnostics.expected_noise_energy are set at 15 %. The flat model's kick is
# amplitude * sqrt(dt_EPW * dt_l), so its seed level does not depend on n_sub either.


def _noise_cfg(n_sub, model, landau=True):
    raw = _combined_raw(raman_absorption=20.0, absorption=False)
    raw["terms"]["epw"]["damping"]["landau"] = landau
    # n = n_env: the combined field's damping exp(-nu_R dt (n/n_env)^2) is then the uniform rate
    # the noise kick is balanced against
    raw["density"] = {"basis": "uniform", "val": 0.25}
    raw["grid"]["light_substeps"] = n_sub
    raw["terms"]["epw"]["source"].update({"noise": True, "noise_model": model, "noise_amplitude": 1.0, "noise_seed": 3})
    return _finish(raw)


def _combined_noise_steady_state(cfg, n_steps=450, n_warm=300):
    """Mean of sum_k k^2 |phi_k|^2 over the last n_steps - n_warm EPW steps from a quiet start."""
    import jax

    from adept._lpse2d_cpp.core.combined import CombinedSolver

    solver = CombinedSolver(cfg)
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    y = {"E0": jnp.zeros((nx, ny, 3), complex), "E1": jnp.zeros((nx, ny, 3), complex)}
    step = jax.jit(lambda t, y: solver(t, y, {}, E0_fn=lambda t: y["E0"]))
    samples = []
    for i in range(n_steps):
        E0, E1, phi_k = step(i * cfg["grid"]["dt"], y)
        y = {"E0": E0, "E1": E1}
        if i >= n_warm:
            samples.append(float(jnp.sum(solver.k_sq * jnp.abs(phi_k) ** 2)))
    return solver, np.mean(samples)


def test_combined_thermal_noise_needs_only_the_raman_absorption():
    """The combined field's damping is the Raman absorption, so thermal noise with the EPW Landau
    damping and collisions both off and terms.light.raman_absorption > 0 is a valid combined deck
    (PR #372 review): SplitStep sets up (before the fix it also built the never-stepped separate EPW
    solver, whose thermal noise refused the deck for lack of EPW damping), and the combined noise kick
    is nonzero and balanced against nu_R."""
    from adept._lpse2d_cpp.core.epw import noise_step
    from adept._lpse2d_cpp.core.vector_field import SplitStep

    cfg = _noise_cfg(1, "thermal", landau=False)
    step = SplitStep(cfg)
    assert step.epw is None
    assert noise_step(cfg)[1] == pytest.approx(20.0, rel=1e-12)
    assert float(jnp.max(jnp.abs(step.combined.noise_kick))) > 0.0


def test_combined_flat_noise_steady_state_is_independent_of_the_light_substeps():
    levels = {}
    for n_sub in (2, 8):
        solver, levels[n_sub] = _combined_noise_steady_state(_noise_cfg(n_sub, "flat"))
        assert solver.n_sub == n_sub
    assert levels[8] / levels[2] == pytest.approx(1.0, rel=0.15)


@pytest.mark.parametrize("model", ["thermal", "flat"])
def test_combined_noise_matches_the_growth_fit_floor(model):
    """diagnostics.expected_noise_energy integrates the kick the combined solver applies (at its
    light sub-step, with the Raman rate), so the late-time floor equals the simulated steady state."""
    from adept._lpse2d_cpp.core.epw import noise_kick_spectrum, noise_step
    from adept._lpse2d_cpp.diagnostics import expected_noise_energy

    cfg = _noise_cfg(4, model)
    dt_noise, nu = noise_step(cfg)
    assert dt_noise == pytest.approx(cfg["grid"]["dt"] / 4, rel=1e-12)
    assert nu == pytest.approx(20.0, rel=1e-12)
    solver, level = _combined_noise_steady_state(cfg)
    np.testing.assert_allclose(
        np.asarray(solver.noise_kick), noise_kick_spectrum(cfg, dt=dt_noise, nu_coll=nu), rtol=1e-12, atol=0
    )
    derived = cfg["units"]["derived"]
    grid = cfg["grid"]
    prefactor = 0.25 * grid["dx"] * derived["x_norm"] * derived["e_norm"] ** 2 / (grid["nx"] * grid["ny"] ** 2)
    assert prefactor * level / expected_noise_energy(cfg, 1.0e3) == pytest.approx(1.0, rel=0.15)


# ---- Raman seed on the combined path (PR #372 review) -----------------------------------------------
# Tolerances fixed before the run, the same as the separate solver's seed test
# (test_spectral_light.test_spectral_seed_injector_launches_the_exact_amplitude_leftward): bulk
# amplitude 1 %, ripple 2 %, wavenumber 1 %. Before the fix the combined solver never read
# drivers.E1, so with the pump off and noise off E1 stayed identically zero. That test's 1 %
# rightward-leakage bound is not carried over: in this geometry (n/n_env = 0.8, region > 3.2 sigma
# right of the injector) the separate spectral solver itself leaves 1.4 % at 180 steps (combined
# 1.3 %), so the bound measures the geometry, not the wiring. The seed source is instead checked
# to equal the separate solver's (an identity at n_env = n_c/4, where w1 = wp0; rtol 1e-12).


def test_combined_seed_injector_launches_the_exact_amplitude_leftward():
    """drivers.E1 seeds the transverse part of the combined field at the combined carrier wp0
    (LPSE's Raman class has W1 = wpe in combined mode): the smooth injector launches
    |E1_y| = A / eps^(1/4), eps = 1 - n/n_env, as a leftward wave at k = sqrt(wp0^2 - wpe^2)/c,
    and the purely transverse seed leaves the derived potential at zero."""
    from adept._lpse2d_cpp.core.vector_field import SplitStep

    with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
        cfg = deepcopy(yaml.safe_load(fi))
    cfg["units"]["envelope density"] = 0.25
    cfg["density"] = {"basis": "uniform", "val": 0.2}
    cfg["grid"].update({"xmax": "20um", "tmax": "10fs", "ymax": "0.02um", "ymin": "-0.02um"})
    cfg["terms"]["epw"]["boundary"]["x"] = "absorbing"
    cfg["terms"]["epw"]["source"].update({"noise": False, "tpd": True, "srs": True})
    cfg["terms"]["epw"]["solver"] = "combined"
    cfg["terms"]["light"] = {"solver": "spectral", "pump_depletion": False}
    cfg["drivers"]["E1"] = {"intensity": "1.0e+12W/cm^2", "delta_omega": 0.0, "turn_on_time": "10fs", "offset": "7um"}
    cfg = _finish(cfg)
    del cfg["drivers"]["E0"]

    step = SplitStep(cfg)
    assert step.epw_solver == "combined" and step.combined.seed_enabled
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    state = {
        "epw": jnp.zeros((nx, ny), dtype=jnp.complex128).view(jnp.float64),
        "E0": jnp.zeros((nx, ny, 2), dtype=jnp.complex128).view(jnp.float64),
        "E1": jnp.zeros((nx, ny, 2), dtype=jnp.complex128).view(jnp.float64),
    }
    args = {"drivers": {"E1": cfg["drivers"]["E1"]["derived"]}}
    for i in range(180):
        state = step(jnp.asarray(i * cfg["grid"]["dt"]), dict(state), args)

    e1y = np.asarray(state["E1"].view(jnp.complex128))[:, 0, 1]
    x = np.asarray(cfg["grid"]["x"])
    derived = cfg["units"]["derived"]
    n_over_env = 0.2 / 0.25
    eps = 1.0 - n_over_env
    k_seed = derived["wp0"] * np.sqrt(eps) / derived["c"]
    bulk = slice(int(np.argmin(np.abs(x - 5.0))), int(np.argmin(np.abs(x - 10.0))))
    expected = cfg["drivers"]["E1"]["derived"]["amplitude"] / eps**0.25
    np.testing.assert_allclose(np.mean(np.abs(e1y[bulk])), expected, rtol=0.01)
    assert np.std(np.abs(e1y[bulk])) < 0.02 * expected
    k_measured = np.polyfit(x[bulk], np.unwrap(np.angle(e1y[bulk])), 1)[0]
    assert k_measured < 0
    np.testing.assert_allclose(abs(k_measured), k_seed, rtol=0.01)
    # the seed is transverse: no longitudinal (EPW) part, so the derived potential stays zero
    assert float(jnp.max(jnp.abs(state["epw"]))) < 1e-12 * expected


def test_combined_seed_source_equals_the_separate_seed_source_at_quarter_critical():
    """At n_env = n_c/4 the combined carrier wp0 equals the Raman envelope frequency w1 = w0 - wp0,
    so the combined seed source is the separate spectral solver's, term for term."""
    from adept._lpse2d_cpp.core.combined import CombinedSolver
    from adept._lpse2d_cpp.core.spectral_light import SpectralRamanLight

    def cfg_for(solver):
        with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
            cfg = deepcopy(yaml.safe_load(fi))
        cfg["units"]["envelope density"] = 0.25
        cfg["density"] = {"basis": "uniform", "val": 0.2}
        cfg["grid"].update({"xmax": "20um", "tmax": "10fs", "ymax": "0.5um", "ymin": "-0.5um"})
        cfg["terms"]["epw"]["boundary"]["x"] = "absorbing"
        both = solver == "combined"
        cfg["terms"]["epw"]["source"].update({"noise": False, "tpd": both, "srs": True})
        if both:
            cfg["terms"]["epw"]["solver"] = "combined"
        cfg["terms"]["light"] = {"solver": "spectral", "pump_depletion": False}
        cfg["drivers"]["E1"] = {
            "intensity": "1.0e+12W/cm^2",
            "delta_omega": 0.003,
            "turn_on_time": "10fs",
            "offset": "7um",
            "yw": "0.6um",
        }
        return _finish(cfg)

    combined = CombinedSolver(cfg_for("combined"))
    cfg_s = cfg_for("separate")
    separate = SpectralRamanLight(cfg_s)
    assert combined.wp0 == pytest.approx(separate.w1, rel=1e-12)
    assert combined.i1 == separate.i1
    seed_args = cfg_s["drivers"]["E1"]["derived"]
    for t in (0.004, 0.017, 0.05):
        np.testing.assert_allclose(
            np.asarray(combined.calc_seed_source(t, seed_args)),
            np.asarray(separate.calc_seed_source(t, seed_args)),
            rtol=1e-12,
            atol=0,
        )


def test_combined_seed_injector_refuses_an_evanescent_position():
    """The combined field's light is evanescent where n >= n_env (carrier wp0); setup says so."""
    from adept._lpse2d_cpp.core.combined import CombinedSolver

    with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
        cfg = deepcopy(yaml.safe_load(fi))
    cfg["grid"].update({"xmax": "20um", "tmax": "10fs", "ymax": "0.02um", "ymin": "-0.02um"})
    cfg["terms"]["epw"]["boundary"]["x"] = "absorbing"
    cfg["terms"]["epw"]["source"].update({"noise": False, "tpd": True, "srs": True})
    cfg["terms"]["epw"]["solver"] = "combined"
    cfg["terms"]["light"] = {"solver": "spectral", "pump_depletion": False}
    cfg["drivers"]["E1"] = {"intensity": "1.0e+12W/cm^2", "offset": "7um"}
    cfg = _finish(cfg)  # uniform n = n_env = 0.2
    with pytest.raises(ValueError, match="evanescent"):
        CombinedSolver(cfg)


# ---- the combined carrier wp0 outside the combined solver (PR #372 review round 4) -----------------


def _off_quarter_cfg(solver, n_env, density, *, iaw=None, absorption=False, wavelength=None, seed=False):
    with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
        cfg = deepcopy(yaml.safe_load(fi))
    cfg["units"]["envelope density"] = n_env
    if wavelength is not None:
        cfg["units"]["laser_wavelength"] = wavelength
    cfg["density"] = {"basis": "uniform", "val": density}
    cfg["grid"].update({"xmax": "20um", "tmax": "10fs", "ymax": "0.02um", "ymin": "-0.02um"})
    cfg["terms"]["epw"]["boundary"]["x"] = "absorbing"
    combined = solver == "combined"
    # srs_k_filter on (plan 2's default is off): the k-filter cutoff check is exercised on both solvers
    cfg["terms"]["epw"]["source"].update({"noise": False, "tpd": combined, "srs": True, "srs_k_filter": True})
    cfg["terms"]["epw"]["solver"] = solver
    cfg["terms"]["light"] = {"solver": "spectral", "pump_depletion": False, "absorption": absorption}
    if iaw is not None:
        cfg["terms"]["iaw"] = iaw
    if seed:
        cfg["drivers"]["E1"] = {
            "intensity": "1.0e+12W/cm^2",
            "delta_omega": 0.0,
            "turn_on_time": "10fs",
            "offset": "7um",
        }
    return _finish(cfg)


def test_combined_iaw_drive_thermal_term_and_raman_absorption_use_the_combined_carrier():
    """With terms.epw.solver: combined the IAW sees the Raman light at the combined carrier wp0: its
    ponderomotive coefficient is 1/wp0^2, the thermal-filamentation Raman term's critical density is
    n_env and its absorption rate the NRL value at lambda_0 w0/wp0 (a numeric rate scales by
    (wp0/w0)^2). At n_env = 0.2 (w1 = 1.24 wp0). Exact identities, rtol 1e-12, fixed before the
    run; the separate solver keeps w1."""
    from adept._lpse2d_cpp.core.iaw import IonAcousticWave
    from adept._lpse2d_cpp.core.raman import light_absorption_rates

    iaw = {
        "active": True,
        "solver": "spectral",
        "damping": {"landau": 0.1, "collisions": 0.0},
        "thermal_filamentation": {"laser": True, "raman": True},
    }
    cfg_c = _off_quarter_cfg("combined", 0.2, 0.15, iaw=iaw, absorption=True)
    cfg_s = _off_quarter_cfg("separate", 0.2, 0.15, iaw=iaw, absorption=True)
    d = cfg_c["units"]["derived"]
    assert abs(d["w1"] / d["wp0"] - 1.0) > 0.2
    nx, ny = cfg_c["grid"]["nx"], cfg_c["grid"]["ny"]
    amp = 2.0e-3
    e1 = jnp.zeros((nx, ny, 2), dtype=jnp.complex128).at[..., 1].set(amp)
    zero_phi = jnp.zeros((nx, ny), dtype=jnp.complex128)
    zero_e0 = jnp.zeros((nx, ny, 2), dtype=jnp.complex128)
    for cfg, w_expected in ((cfg_c, d["wp0"]), (cfg_s, d["w1"])):
        wave = IonAcousticWave(cfg)
        assert wave.w_raman == w_expected
        drive = np.asarray(wave.ponderomotive_drive(zero_phi, zero_e0, e1))
        np.testing.assert_allclose(drive, wave.ponderomotive_prefactor * amp**2 / w_expected**2, rtol=1e-12)

    # NRL Raman rate at the combined wavelength lambda_0 w0/wp0 (the pump rate of a deck at that wavelength)
    rate0_c, rate1_c = light_absorption_rates(cfg_c)
    lam_c = 0.351 * d["w0"] / d["wp0"]
    np.testing.assert_allclose(
        rate1_c,
        light_absorption_rates(_off_quarter_cfg("combined", 0.2, 0.15, absorption=True, wavelength=f"{lam_c}um"))[0],
        rtol=1e-12,
    )
    # the thermal Raman term: (coefficient * rate1, nc1 = n_env combined, power 2) against the laser's
    wave_c = IonAcousticWave(cfg_c)
    coeff_r, nc1, power_r = wave_c.thermal_terms["raman"]
    coeff_l, nc0, power_l = wave_c.thermal_terms["laser"]
    assert (power_r, power_l, nc0) == (2, 2, 1.0)
    np.testing.assert_allclose(nc1, 0.2, rtol=1e-12)
    np.testing.assert_allclose(coeff_r / coeff_l, rate1_c / rate0_c, rtol=1e-12)
    # a numeric pump rate scales by the carrier ratio squared
    for solver, w in (("combined", d["wp0"]), ("separate", d["w1"])):
        rate0, rate1 = light_absorption_rates(_off_quarter_cfg(solver, 0.2, 0.15, absorption=0.5))
        assert rate0 == 0.5
        np.testing.assert_allclose(rate1, 0.5 * (w / d["w0"]) ** 2, rtol=1e-12)
    # the combined field's damping and its noise calibration read that rate (PR #378 review): a
    # numeric pump rate alone, no raman_absorption
    from adept._lpse2d_cpp.core.combined import CombinedSolver
    from adept._lpse2d_cpp.core.epw import noise_step

    cfg_n = _off_quarter_cfg("combined", 0.2, 0.15, absorption=0.5)
    nu_expected = 0.5 * (d["wp0"] / d["w0"]) ** 2
    np.testing.assert_allclose(CombinedSolver(cfg_n).nu_raman, nu_expected, rtol=1e-12)
    np.testing.assert_allclose(noise_step(cfg_n)[1], nu_expected, rtol=1e-12)


def test_seeded_combined_deck_above_the_separate_cutoff_sets_up_and_runs():
    """n_env = 0.3: the combined light is cut off at n_env = 0.3 nc, the separate Raman light at
    (w1/w0)^2 = 0.205 nc. A seeded box at 0.25 nc is valid for the combined solver; before the fix
    the separate SRS k-filter check refused the box and the never-stepped separate Raman solver
    refused the seed. Through setup and SplitStep (tolerance fixed before the run): the separate
    light solvers are not built and after 80 steps the seed reaches the bulk at A / eps^(1/4),
    eps = 1 - n/n_env, to 5 %. The separate solver still refuses the same box."""
    from adept._lpse2d_cpp.core.vector_field import SplitStep

    cfg = _off_quarter_cfg("combined", 0.3, 0.25, seed=True)
    del cfg["drivers"]["E0"]
    step = SplitStep(cfg)
    assert step.raman is None and step.coupled_light is None and step.combined.seed_enabled
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    state = {
        "epw": jnp.zeros((nx, ny), dtype=jnp.complex128).view(jnp.float64),
        "E0": jnp.zeros((nx, ny, 2), dtype=jnp.complex128).view(jnp.float64),
        "E1": jnp.zeros((nx, ny, 2), dtype=jnp.complex128).view(jnp.float64),
    }
    args = {"drivers": {"E1": cfg["drivers"]["E1"]["derived"]}}
    for i in range(80):
        state = step(jnp.asarray(i * cfg["grid"]["dt"]), dict(state), args)
    e1y = np.asarray(state["E1"].view(jnp.complex128))[:, 0, 1]
    x = np.asarray(cfg["grid"]["x"])
    x_inj = float(x[step.combined.i1])
    bulk = (x > x_inj - 4.0) & (x < x_inj - 2.0)
    eps = 1.0 - 0.25 / 0.3
    np.testing.assert_allclose(
        np.mean(np.abs(e1y[bulk])), cfg["drivers"]["E1"]["derived"]["amplitude"] / eps**0.25, rtol=0.05
    )

    with pytest.raises(ValueError, match="Raman critical density"):
        _off_quarter_cfg("separate", 0.3, 0.25, seed=True)


def test_combined_dissipation_diagnostic_uses_the_combined_damping():
    """epw_dissipation in combined mode is the combined solver's own damping of the EPW (PR #372 review):
    the Landau rate in k-space plus the Raman absorption nu_R (n/n_env + dn f_R)^2 on the EPW energy
    density in x-space -- not the EPW collisions, which the combined solver ignores. Uniform box
    (n = 0.15 nc, n_env = 0.2, dn = 0.05), terms.light.raman_absorption 300/ps, EPW collisions on: with
    Landau off, epw_dissipation = (2 n_env/n) L_c epw_energy, L_c = (1 - exp(-2 nu_R n_eff^2 dt)) / dt;
    with Landau on, plus the k-space Landau term (Parseval). Exact identities, rtol 1e-12, fixed before
    the run. Before the fix the first case reported the EPW collisional loss."""
    from adept._lpse2d_cpp.core.epw import analytic_landau_rate
    from adept._lpse2d_cpp.core.iaw import iaw_feedback_factor
    from adept._lpse2d_cpp.helpers import get_default_save_func, get_save_quantities

    def run(landau, longitudinal=False):
        with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
            cfg = deepcopy(yaml.safe_load(fi))
        cfg["units"]["envelope density"] = 0.2
        cfg["density"] = {"basis": "uniform", "val": 0.15}
        cfg["grid"].update({"xmax": "12.8um", "tmax": "10fs", "ymax": "0.02um", "ymin": "-0.02um"})
        cfg["terms"]["epw"]["boundary"] = {"x": "periodic", "y": "periodic"}
        cfg["terms"]["epw"]["damping"] = {"collisions": True, "landau": landau}
        cfg["terms"]["epw"]["source"].update({"noise": False, "tpd": True, "srs": True})
        cfg["terms"]["epw"]["solver"] = "combined"
        cfg["terms"]["light"] = {
            "solver": "spectral",
            "pump_depletion": False,
            "absorption": False,
            "raman_absorption": 300.0,
        }
        if longitudinal:
            cfg["terms"]["light"]["raman_absorption"] = False
            cfg["terms"]["epw"]["damping"]["combined_collisions"] = "longitudinal"
        cfg = get_save_quantities(_finish(cfg))
        nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
        rng = np.random.default_rng(13)
        phi_k = 1e-3 * (rng.normal(size=(nx, ny)) + 1j * rng.normal(size=(nx, ny)))
        phi_k = phi_k * np.asarray(cfg["grid"]["low_pass_filter_grid"])
        zeros = jnp.zeros((nx, ny, 2), dtype=jnp.complex128).view(jnp.float64)
        state = {
            "epw": jnp.asarray(phi_k).view(jnp.float64),
            "E0": zeros,
            "E1": zeros,
            "iaw_density": jnp.full((nx, ny), 0.05),
        }
        out = get_default_save_func(cfg)["func"](0.0, state, None)
        return cfg, phi_k, out

    cfg, _, out = run(landau=False)
    d, grid = cfg["units"]["derived"], cfg["grid"]
    dt = grid["dt"]
    assert d.get("nu_coll", 0.0) > 0.0  # the EPW collisions are configured, and must not count
    f_r = np.asarray(iaw_feedback_factor(cfg, "raman"))
    assert np.ptp(f_r) == 0.0
    loss_c = (1.0 - np.exp(-2.0 * 300.0 * (0.75 + 0.05 * float(f_r.flat[0])) ** 2 * dt)) / dt
    factor = 2.0 / 0.75
    assert float(out["epw_dissipation"]) == pytest.approx(factor * loss_c * float(out["epw_energy"]), rel=1e-12)

    cfg, phi_k, out = run(landau=True)
    grid = cfg["grid"]
    nx, ny = grid["nx"], grid["ny"]
    k_sq = np.asarray(grid["kx"])[:, None] ** 2 + np.asarray(grid["ky"])[None, :] ** 2
    loss_l = (1.0 - np.exp(-2.0 * np.asarray(analytic_landau_rate(cfg)) * dt)) / dt
    assert np.any(loss_l * np.abs(phi_k) > 0.0)
    prefactor = 0.25 * grid["dx"] * d["x_norm"] * d["e_norm"] ** 2
    landau_part = prefactor * factor * np.sum(loss_l * k_sq * np.abs(phi_k) ** 2) / (nx * ny**2)
    want = landau_part + factor * loss_c * float(out["epw_energy"])
    assert float(out["epw_dissipation"]) == pytest.approx(want, rel=1e-12)

    cfg, phi_k, out = run(landau=True, longitudinal=True)
    rate = np.asarray(analytic_landau_rate(cfg)) + d["nu_coll"]
    loss = -np.expm1(-2.0 * rate * dt) / dt
    want = prefactor * factor * np.sum(loss * k_sq * np.abs(phi_k) ** 2) / (nx * ny**2)
    assert float(out["epw_dissipation"]) == pytest.approx(want, rel=1e-12)


def test_combined_boundary_loss_diagnostic_uses_the_combined_layer():
    """epw_boundary_loss in combined mode is the loss in the combined field's own absorbing layer
    (LPSE's double-exponential one, grid.combined_absorbing_boundaries), which the combined solver
    applies, not the EPW layer: prefactor * sum_x <factor |E|^2 (1 - B_c^2) / dt>_y. Exact, rtol 1e-12,
    fixed before the run; the two layers differ on this grid."""
    from adept._lpse2d_cpp.helpers import get_default_save_func, get_save_quantities

    with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
        cfg = deepcopy(yaml.safe_load(fi))
    cfg["units"]["envelope density"] = 0.2
    cfg["density"] = {"basis": "uniform", "val": 0.15}
    cfg["grid"].update({"xmax": "12.8um", "tmax": "10fs", "ymax": "0.02um", "ymin": "-0.02um"})
    cfg["terms"]["epw"]["boundary"] = {"x": "absorbing", "y": "periodic"}
    cfg["terms"]["epw"]["damping"] = {"collisions": False, "landau": False}
    cfg["terms"]["epw"]["source"].update({"noise": False, "tpd": True, "srs": True})
    cfg["terms"]["epw"]["solver"] = "combined"
    cfg["terms"]["light"] = {"solver": "spectral", "pump_depletion": False}
    cfg = get_save_quantities(_finish(cfg))
    grid, d = cfg["grid"], cfg["units"]["derived"]
    b_c = np.asarray(grid["combined_absorbing_boundaries"])
    assert np.max(np.abs(b_c - np.asarray(grid["absorbing_boundaries"]))) > 1e-6
    nx, ny = grid["nx"], grid["ny"]
    rng = np.random.default_rng(17)
    phi_k = (
        1e-3 * (rng.normal(size=(nx, ny)) + 1j * rng.normal(size=(nx, ny))) * np.asarray(grid["low_pass_filter_grid"])
    )
    zeros = jnp.zeros((nx, ny, 2), dtype=jnp.complex128).view(jnp.float64)
    out = get_default_save_func(cfg)["func"](
        0.0, {"epw": jnp.asarray(phi_k).view(jnp.float64), "E0": zeros, "E1": zeros}, None
    )
    kx, ky = np.asarray(grid["kx"]), np.asarray(grid["ky"])
    e_sq = np.abs(np.fft.ifft2(-1j * kx[:, None] * phi_k)) ** 2 + np.abs(np.fft.ifft2(-1j * ky[None, :] * phi_k)) ** 2
    factor = 2.0 * cfg["units"]["envelope density"] / np.asarray(grid["background_density"])
    prefactor = 0.25 * grid["dx"] * d["x_norm"] * d["e_norm"] ** 2
    want = prefactor * np.sum(np.mean(factor * e_sq * (1.0 - b_c**2) / grid["dt"], axis=1))
    assert float(out["epw_boundary_loss"]) == pytest.approx(want, rel=1e-12)


def test_combined_absorption_follows_the_evolved_ion_density():
    """The combined field's collisional damping and the evolved pump's absorption take the effective
    density with the IAW perturbation, through each wave's feedback switch, as RamanLight /
    CoupledLight do (PR #378 review). Sources on but each wave alone (a transverse field cannot
    deplete the pump, and the unified source needs both); n = 0.15 nc, n_env = 0.2, local feedback.
    A uniform iaw_density = 0.05 makes every density-dependent factor of the step a uniform scalar,
    so one EPW step with it over the same step without it is exactly
    exp(-nu_R dt ((n/n_env)^2 (1 + dn)^2 - (n/n_env)^2)) for a transverse E1 plane wave and
    exp(-nu_0 dt ((n (1 + dn))^2 - n^2)) for a pump plane wave, in modulus. Exact identities,
    rtol 1e-10, fixed before the run; before the fix both ratios were 1.
    Disclosure: the first version compared one step's absolute interior decay with the absorption
    law and missed it by 3e-4 -- the absorbing x layers act in x-space and the spectral propagator
    carries their deficit into the interior within the step. The with/without-IAW ratio cancels the
    layers exactly; the tolerance is unchanged."""
    from adept._lpse2d_cpp.core.combined import CombinedSolver

    with open("tests/test_lpse2d_cpp/configs/srs.yaml") as fi:
        cfg = deepcopy(yaml.safe_load(fi))
    cfg["units"]["envelope density"] = 0.2
    cfg["density"] = {"basis": "uniform", "val": 0.15}
    cfg["grid"].update({"xmax": "12.8um", "tmax": "10fs", "ymax": "0.02um", "ymin": "-0.02um"})
    cfg["terms"]["epw"]["boundary"]["x"] = "absorbing"
    cfg["terms"]["epw"]["damping"] = {"collisions": False, "landau": False}
    cfg["terms"]["epw"]["source"].update({"noise": False, "tpd": True, "srs": True})
    cfg["terms"]["epw"]["solver"] = "combined"
    cfg["terms"]["light"] = {
        "solver": "spectral",
        "pump_depletion": True,
        "absorption": 300.0,
        "raman_absorption": 200.0,
    }
    cfg["terms"]["iaw"] = {"active": True, "solver": "spectral", "damping": {"landau": 0.1, "collisions": 0.0}}
    cfg = _finish(cfg)
    solver = CombinedSolver(cfg)
    nx, ny = cfg["grid"]["nx"], cfg["grid"]["ny"]
    x = np.asarray(cfg["grid"]["x"])
    dt = cfg["grid"]["dt"]
    dn = 0.05
    n_over_env = 0.15 / 0.2
    pump_args = {
        **cfg["drivers"]["E0"]["derived"],
        "delta_omega": jnp.zeros(1),
        "intensities": jnp.zeros((1, ny)),
        "phases": jnp.zeros((1, ny)),
    }
    k = float(np.asarray(cfg["grid"]["kx"])[8])
    zero = jnp.zeros((nx, ny, 2), dtype=jnp.complex128)
    plane = zero.at[..., 1].set(jnp.asarray(1.0e-3 * np.exp(1j * k * x)[:, None] * np.ones((1, ny))))
    epw = jnp.zeros((nx, ny), dtype=jnp.complex128)
    with_iaw = {"epw": epw, "iaw_density": jnp.full((nx, ny), dn)}
    without = {"epw": epw}

    def modulus_ratio(index, with_args):
        a = np.asarray(solver(0.0, {**with_iaw, **with_args}, {"E0": pump_args})[index])[..., 1]
        b = np.asarray(solver(0.0, {**without, **with_args}, {"E0": pump_args})[index])[..., 1]
        kept = np.abs(b) > 1.0e-3 * np.abs(b).max()
        return np.abs(a[kept]) / np.abs(b[kept])

    ratio1 = modulus_ratio(1, {"E0": zero, "E1": plane})
    np.testing.assert_allclose(ratio1, np.exp(-200.0 * dt * n_over_env**2 * ((1.0 + dn) ** 2 - 1.0)), rtol=1e-10)
    ratio0 = modulus_ratio(0, {"E0": plane, "E1": zero})
    np.testing.assert_allclose(ratio0, np.exp(-300.0 * dt * 0.15**2 * ((1.0 + dn) ** 2 - 1.0)), rtol=1e-10)


@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("longitudinal", [False, True])
def test_prescribed_xy_matches_combined_and_adjoint(noise, longitudinal):
    import jax

    from adept._lpse2d_cpp.core.combined import CombinedSolver

    raw = _combined_raw(raman_absorption=False if longitudinal else 2.0)
    raw["terms"]["epw"]["damping"].update(
        landau=longitudinal, collisions=longitudinal, combined_collisions="longitudinal" if longitudinal else "raman"
    )
    raw["terms"]["epw"]["boundary"]["x"] = "absorbing"
    raw["terms"]["epw"]["source"].update(
        tpd=True, srs=True, noise=noise, noise_model="flat", noise_seed=3, noise_amplitude=1.0
    )
    raw["grid"]["light_substeps"] = 2
    cfg = _finish(raw)
    s = CombinedSolver(cfg)
    field = _random_transverse(cfg, 1) + _field_from_phi(_random_phi(cfg, 2), cfg)
    pump = _random_transverse(cfg, 3) * 1e10

    def rollout(scale, fast):
        def laser(t):
            return pump * scale * jnp.exp(5j * t)

        if fast:
            xy = jnp.moveaxis(field, -1, 0)
            for i in range(s.n_sub):
                t = s.dt + i * s.dt_l
                xy = s.advance_xy_substep(t, xy, jnp.moveaxis(laser(t), -1, 0))
            result = jnp.moveaxis(xy, 0, -1)
        else:
            result = s(s.dt, {"E0": pump, "E1": field}, {}, E0_fn=laser)[1]
        return jnp.sum(abs(result) ** 2), result

    run = jax.jit(jax.value_and_grad(rollout, has_aux=True), static_argnums=1)
    (_, reference), grad = run(1.0, False)
    (_, xy), xy_grad = run(1.0, True)
    np.testing.assert_allclose(xy, reference, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(xy_grad, grad, rtol=1e-10, atol=1e-15)
    if noise:
        xy, laser = (jnp.moveaxis(x, -1, 0) for x in (field, pump))
        gated = s.advance_xy_substep(s.dt, xy, laser, noise_stop_ps=s.dt)
        s.noise_enabled = False
        np.testing.assert_array_equal(gated, s.advance_xy_substep(s.dt, xy, laser))


def test_prescribed_xy_rejects_incompatible_physics_and_shapes():
    from adept._lpse2d_cpp.core.combined import CombinedSolver

    s = CombinedSolver(_cfg())
    xy = jnp.zeros((2, s.nx, s.ny), complex)
    with pytest.raises(ValueError, match="shape"):
        s.advance_xy_substep(0.0, xy, xy[:1])
    for key, value in (
        ("sources_on", False),
        ("pump_depletion", True),
        ("seed_enabled", True),
        ("evolved_landau", True),
        ("pump_filter_enabled", True),
        ("source_mask", xy[0].real),
        ("source_mask1", xy[0].real),
    ):
        original = getattr(s, key)
        setattr(s, key, value)
        with pytest.raises(ValueError, match="XY requires"):
            s.advance_xy_substep(0.0, xy, xy)
        setattr(s, key, original)


@pytest.mark.parametrize("landau", [False, True])
@pytest.mark.parametrize("collisions", [False, True])
def test_hfhi_oblique_mode_decay(landau, collisions):
    """One RES-343 subcycled step on an EPW, two light polarizations and a uniform field."""
    from adept._lpse2d_cpp.core.combined import CombinedSolver
    from adept._lpse2d_cpp.core.epw import analytic_landau_rate

    raw = _combined_raw()
    raw["units"]["reference electron temperature"] = "4000eV"
    raw["density"]["val"] = 0.25
    raw["grid"].update(
        dt="0.5fs",
        dx="0.125um",
        xmax="8um",
        ymin="-4um",
        ymax="4um",
        light_substeps=2,
        low_pass_filter=0.8,
        dealias="rectangular",
    )
    raw["terms"]["epw"]["source"].update(tpd=True, srs=True)
    raw["terms"]["epw"]["damping"].update(landau=landau, collisions=collisions, combined_collisions="longitudinal")
    cfg = _finish(raw)
    s = CombinedSolver(cfg)
    i = 24
    k = float(s.kx[i])
    k2 = 2 * k**2
    wave = jnp.exp(1j * k * (s.x[:, None] + s.y[None, :]))[..., None]
    longitudinal = wave * jnp.array([1.0, 1.0, 0.0])
    transverse = wave * jnp.array([-1j, 1j, 2.0])
    field = longitudinal + transverse + 0.5
    gamma = float(analytic_landau_rate(cfg)[i, i])
    assert (gamma > 1) if landau else (gamma == 0)
    # NRL amplitude rate at 351 nm, n_c/4, 4 keV, Z=6 is already nu_ei / 2.
    nu = 0.601018286 if collisions else 0.0
    assert s.epw_damping.collisions_per_ps == pytest.approx(nu)
    decay = np.exp(-(gamma + nu) * s.dt)
    expected = (
        longitudinal * decay * np.exp(-1.5j * s.vte_sq * k2 / s.wp0 * s.dt)
        + transverse * np.exp(-0.5j * s.c**2 * k2 / s.wp0 * s.dt)
        + 0.5
    )
    zero = jnp.zeros_like(field)
    actual = s(0.0, {"E1": field, "E0": zero}, {}, E0_fn=lambda t: zero)[1]
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
    np.testing.assert_allclose(s.epw_energy(actual), 2 * decay**2, atol=2e-12, rtol=0)

    xy = jnp.moveaxis(field[..., :2], -1, 0)
    for sub in range(s.n_sub):
        xy = s.advance_xy_substep(sub * s.dt_l, xy, jnp.zeros_like(xy))
    np.testing.assert_allclose(jnp.moveaxis(xy, 0, -1), expected[..., :2], atol=2e-12, rtol=0)


def test_longitudinal_thermal_noise_and_rate_override():
    from adept._lpse2d_cpp.core.combined import CombinedSolver
    from adept._lpse2d_cpp.core.epw import noise_kick_spectrum, noise_step

    raw = _combined_raw()
    raw["grid"]["light_substeps"] = 2
    raw["terms"]["epw"]["damping"].update(combined_collisions="longitudinal", collisions=5, landau=False)
    raw["terms"]["epw"]["source"].update(noise=True, noise_model="thermal", noise_seed=3)
    cfg = _finish(raw)
    s = CombinedSolver(cfg)
    assert noise_step(cfg) == (s.dt_l, 5.0)
    np.testing.assert_allclose(s.noise_kick, noise_kick_spectrum(cfg, dt=s.dt_l, nu_coll=5.0))
    phi = _random_phi(cfg, 3)
    evolved = jnp.full_like(s.k_sq, 7.0)
    result = s.propagate_combined(_field_from_phi(phi, cfg), evolved)
    np.testing.assert_allclose(s.potential(result), phi * s.disp_L * np.exp(-12.0 * s.dt_l), atol=1e-12)


def test_reject_overlapping_combined_collision_models():
    from adept._lpse2d_cpp.core.combined import CombinedSolver

    raw = _combined_raw(absorption=True)
    raw["terms"]["epw"]["damping"].update(combined_collisions="longitudinal", collisions=True)
    with pytest.raises(ValueError, match="Raman absorption"):
        CombinedSolver(_finish(raw))


@pytest.mark.parametrize("solver,light", [("combined", "fd"), ("separate", "spectral")])
def test_longitudinal_collision_mode_requires_combined_spectral(solver, light):
    raw = _combined_raw(solver=light)
    raw["terms"]["epw"]["solver"] = solver
    raw["terms"]["epw"]["damping"].update(combined_collisions="longitudinal", collisions=True)
    with pytest.raises(ValueError, match="combined EPW and spectral light"):
        _finish(raw)
