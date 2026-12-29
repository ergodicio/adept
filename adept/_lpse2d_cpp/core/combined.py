"""Combined TPD + SRS solver (``terms.epw.solver: combined``).

This is the original LPSE ``lw.solver = combined`` formulation, which LPSE requires
whenever TPD and SRS are both on (users guide 1.5: the four separate envelope
equations "are not valid for simultaneous TPD and SRS"). One complex vector field
``E1``, enveloped at the reference plasma frequency ``wp0`` (= ``w0 - wp0`` at the
envelope density n_c/4, so the Raman light and the plasma wave share a carrier),
carries the Raman scattered light as its transverse part and the EPW as its
longitudinal part. The potential ``phi_k = i k . E1_k / k^2`` is *derived* from it
every step (``ZakharovSolver::makePotentialFromE_fft``) for the diagnostics, the IAW
ponderomotive drive and the HPE tracker; it is not an independent state variable.

By default the collision model follows LPSE. With
``terms.epw.damping.combined_collisions: longitudinal``, set Raman absorption
to zero and apply ``terms.epw.damping.collisions`` only to the longitudinal
projection alongside Landau damping. The noise uses the same collision rate.

Per light sub-step (``LightSolver::evolveSpectral``, ``LightSolver.cpp:3600-3779``):

1. x-space scattering potential on the whole field, ``exp(-i dt wp0/2 (n_tot/n_env - 1))``
   (the EPW density detuning, identical to the light detuning at carrier ``wp0``), and
   the collisional damping ``exp(-nu_R dt (n/n_env)^2)``, ``n`` with the IAW perturbation --
   LPSE damps the combined field with the Raman light's absorption (``raman.evolution.absorption``,
   ``terms.light.raman_absorption``) at the field's own critical density, ``n_env``, and
   ignores ``lw.collisionalDampingRate`` (``LightSolver::calculateScatteringPotential``);
2. the unified source, forward Euler (``LightSolver.cpp:4239``):

       dE1/dt = -i e/(4 me w0) e^{-i (w0 - 2 wp0) t} [ grad(E0 . E1*) + (1 - w0/wp0) E0 (div E1)* ]

   whose longitudinal part is the TPD source of ``epw.py`` (both terms) plus the SRS
   source (from ``E0 . E1_T*``), and whose transverse part is the Raman-light
   generation of ``raman.py`` (from ``E0 (div E1_L)*``) -- one expression for all four
   couplings, with no separate-envelope approximation between them;
3. the k-space propagator with the 2x2 longitudinal/transverse projector
   (``LightSolver.cpp:3684-3743``): ``exp(-i dt 3 vte^2 k^2/(2 wp0) - gamma_L dt)`` on
   ``k k/k^2 E1`` (Bohm-Gross dispersion and Landau damping) and
   ``exp(-i dt c^2 k^2/(2 wp0))`` on ``(I - k k/k^2) E1`` (light near its cutoff), with
   the k > 0 modes outside the retained band zeroed and the k = 0 mode left untouched, as
   LPSE (the absolute-SRS light near n_c/4 sits at k_x ~ 0);
4. the EPW noise source on the longitudinal part (``noise_model`` as in ``epw.py``), built
   for the light sub-step with the selected collision rate
   (``LwSolver::addNoise_combinedSolver_spectral(dt)``, ``ZakharovSolver::addNoiseToPotential_fft``);
5. the absorbing layers.

A Raman seed (``drivers.E1``) is the spectral light solver's smooth injector on the transverse
components (``y``, and ``z`` by ``drivers.E1.polarization``), added with the unified source at the
combined carrier ``wp0`` (LPSE's Raman class injects at ``W1 = wpe`` in combined mode,
``LightSolver.cpp:2404-2406``).

With ``terms.light.pump_depletion`` the pump advances in the same sub-step with the
spectral propagator and LPSE's unified depletion term (``LightSolver.cpp:4265``)

    dE0/dt = i e/(2 me w0) e^{+i (w0 - 2 wp0) t} E1 (div E1)

which contains both the SRS depletion (``E1_T div E1``, ``i e/(4 me w1)`` at n_c/4)
and the TPD depletion (``E1_L div E1``), unprojected: LPSE takes the transverse part of
source terms only outside combined mode (``LightSolver.cpp:4325``), so
``terms.light.tpd_projection`` does not apply here. The pump's k-space step propagates its
transverse part and keeps its longitudinal part on the light band (the anti-aliased band and
``terms.light.max_wavenumber``, not ``terms.epw.max_wavenumber``) and zeroes every k > 0
component outside it (LPSE's laser class, ``LightSolver.cpp:3689-3741``). Otherwise the pump is
the prescribed field of ``laser.py``.
"""

import numpy as np
from jax import Array, lax
from jax import numpy as jnp

from adept._base_ import get_envelope
from adept._lpse2d_cpp.core.epw import (
    EPWDamping,
    analytic_landau_rate,
    longitudinal_collision_rate,
    noise_kick_spectrum,
    noise_step,
)
from adept._lpse2d_cpp.core.kap import KapPhases
from adept._lpse2d_cpp.core.light import CoupledLight
from adept._lpse2d_cpp.core.pulse import PulseShape
from adept._lpse2d_cpp.core.raman import RamanLight, light_absorption_rates, light_source_mask
from adept._lpse2d_cpp.core.spectral_light import (
    SmoothPumpInjector,
    SpectralRamanLight,
    gaussian_injector_profile,
    smooth_seed_source,
    transverse_propagate,
)
from adept._lpse2d_cpp.core.timeline import as_linear
from adept._lpse2d_cpp.core.vector import dot_conj, fft2c, ifft2c, k_dot, split_k


def _masked(field: Array, mask) -> Array:
    """A vector field times an x-space mask (``1.0`` leaves it untouched)."""
    return field if isinstance(mask, float) else field * mask[..., None]


def longitudinal_transverse(field: Array, kx: Array, ky: Array, one_over_k_sq: Array) -> tuple[Array, Array]:
    """k-space split of an (nx, ny, nc) x-space field into its longitudinal and transverse
    parts, ``(L_k, T_k)`` each (nx, ny, nc); a z component (k_z = 0) is wholly transverse."""
    return split_k(fft2c(field), kx, ky, one_over_k_sq)


def transverse_part(field: Array, kx: Array, ky: Array, one_over_k_sq: Array) -> Array:
    """The transverse (Raman light) part of a combined field, in x-space."""
    _, transverse_k = longitudinal_transverse(field, kx, ky, one_over_k_sq)
    return ifft2c(transverse_k)


def potential_from_field(field: Array, kx: Array, ky: Array, one_over_k_sq: Array, band: Array) -> Array:
    """``phi_k = i k . E_k / k^2`` on the retained band (``makePotentialFromE_fft``)."""
    return 1j * k_dot(fft2c(field), kx, ky) * one_over_k_sq * band


def combined_collision_rate(cfg: dict) -> float:
    """``nu_R`` (1/ps): the combined field's collisional damping rate at ``n = n_env``, the Raman light's
    absorption (``terms.light.raman_absorption``, following ``absorption``) at its own critical density.
    The field is damped by ``exp(-nu_R dt (n/n_env + dn f_R)^2)`` in x-space (``f_R`` the Raman
    class's IAW feedback factor). This is zero in longitudinal collision mode."""
    _, raman_rate = light_absorption_rates(cfg)
    if raman_rate and cfg["terms"]["epw"]["damping"].get("combined_collisions") == "longitudinal":
        raise ValueError("longitudinal EPW collisions require zero Raman absorption (terms.light.raman_absorption)")
    return 0.0 if raman_rate is None else float(raman_rate)


class CombinedSolver(SmoothPumpInjector):
    """Advance the combined Raman-light + EPW field E1 (and the pump when it is evolved)."""

    def __init__(self, cfg: dict):
        grid = cfg["grid"]
        derived = cfg["units"]["derived"]
        source_cfg = cfg["terms"]["epw"]["source"]
        light_cfg = cfg["terms"].get("light", {})

        self.tpd_enabled = bool(source_cfg.get("tpd", False))
        self.srs_enabled = bool(source_cfg.get("srs", False))
        if self.tpd_enabled != self.srs_enabled:
            raise ValueError(
                "terms.epw.solver: combined needs terms.epw.source.tpd and srs both on or both off "
                "(LPSE: 'When lw.solver=combined, both SRS and TPD must be enabled or neither')"
            )
        # the pump's / the combined field's coupling sources (LPSE LightSolver::calculateSources:
        # zeroed at the partner's injector rows, and in the own layer on request)
        self.source_mask0 = light_source_mask(cfg, 0)
        self.source_mask1 = light_source_mask(cfg, 1)
        self.sources_on = self.tpd_enabled
        self.pump_depletion = bool(light_cfg.get("pump_depletion", False))

        self.nx, self.ny = int(grid["nx"]), int(grid["ny"])
        self.dt = grid["dt"]
        self.n_sub = int(grid.get("light_substeps", 1))
        self.dt_l = self.dt / self.n_sub
        self.x = grid["x"]
        self.y = grid["y"]
        self.dx = grid["dx"]
        self.kx = jnp.asarray(grid["kx"])
        self.ky = jnp.asarray(grid["ky"])
        k_sq_np = np.asarray(grid["kx"])[:, None] ** 2 + np.asarray(grid["ky"])[None, :] ** 2
        self.k_sq = jnp.asarray(k_sq_np)
        self.one_over_k_sq = jnp.asarray(np.where(k_sq_np > 0, 1.0 / np.where(k_sq_np > 0, k_sq_np, 1.0), 0.0))
        band = np.asarray(grid["low_pass_filter_grid"]) * np.where(k_sq_np > 0, 1.0, 0.0)
        cap = light_cfg.get("max_wavenumber")
        if cap is not None:
            band = band * np.where(np.sqrt(k_sq_np) < float(cap) * derived["w0"] / derived["c"], 1.0, 0.0)
        self.band = jnp.asarray(band)
        # the propagators' band: LPSE's LightSolver::evolveSpectral zeroes only k > 0 modes outside
        # the band and leaves k = 0 untouched ("zeroing out the k=0 component causes problems when
        # trying to simulate absolute SRS with spectral light"); the longitudinal part is zero there
        self.propagation_band = jnp.asarray(band + np.where(k_sq_np > 0, 0.0, 1.0))

        self.c = derived["c"]
        self.w0 = derived["w0"]
        self.wp0 = derived["wp0"]
        self.w1 = derived["w1"]
        self.vte_sq = derived["vte_sq"]
        self.e = derived["e"]
        self.me = derived["me"]
        # the Raman light's absorption at its own critical density (n_env for this field), not
        # the EPW's collisions (LightSolver::calculateScatteringPotential, raman class)
        self.nu_raman = combined_collision_rate(cfg)
        self.envelope_density = cfg["units"]["envelope density"]
        self.background_density = grid["background_density"]
        self.n_over_env = self.background_density / self.envelope_density
        # iaw_density (the local fraction delta n / n_b) in units of n_env: n_b / n_env (LPSE)
        from adept._lpse2d_cpp.core.iaw import iaw_feedback_factor

        self.iaw_feedback = iaw_feedback_factor(cfg, "raman")  # the combined field is the Raman class
        self.iaw_feedback0 = iaw_feedback_factor(cfg, "pump")
        self.delta_w = self.w0 - 2.0 * self.wp0

        # propagators over one sub-step
        self.landau_enabled = bool(cfg["terms"]["epw"]["damping"].get("landau", True))
        self.hpe_enabled = bool(cfg["terms"].get("hpe", {}).get("active", False))
        # the state's evolved Landau rate: from the particles (HPE) or the quasilinear VDF with
        # landau_evolution, as the separate EPW solver (LPSE applies the evolved LDgammaE in both)
        qle = cfg["terms"].get("qle", {}) or {}
        self.evolved_landau = self.hpe_enabled or (
            bool(qle.get("active", False)) and bool(qle.get("landau_evolution", False))
        )
        self.landau_rate = analytic_landau_rate(cfg)
        self.disp_L = jnp.exp(-1j * self.dt_l * 1.5 * self.vte_sq / self.wp0 * self.k_sq) * self.band
        self.epw_damping = EPWDamping(self.landau_rate, longitudinal_collision_rate(cfg))
        # Both layouts use the same prepared static propagator. Dynamic rates
        # start from bare dispersion and replace the static Landau spectrum.
        self.prop_L = self.disp_L
        if not self.evolved_landau and (self.landau_enabled or self.epw_damping.collisions_per_ps):
            self.prop_L = self.disp_L * self.epw_damping.factor(self.dt_l)
        self.prop_T = jnp.exp(-1j * self.dt_l * self.c**2 / (2.0 * self.wp0) * self.k_sq) * self.propagation_band
        self.detune = jnp.exp(-1j * self.dt_l * self.wp0 / 2.0 * (self.n_over_env - 1.0))
        self.collisional = jnp.exp(-self.nu_raman * self.dt_l * self.n_over_env**2)
        # the combined field: LPSE's double-exponential layer (the EPW layer inside the Raman
        # light's, setupAbsorbingBoundaries_doubleExponential) with the exp profile
        self.boundary = grid.get("combined_absorbing_boundaries", grid["absorbing_boundaries"]) ** (1.0 / self.n_sub)
        # the pump is LPSE's laser class: its own (5e3/ps) absorber, not the EPW one -- at the EPW
        # rate the injected pump reflects off both walls into a standing wave (see helpers)
        self.light_boundary = grid["light_absorbing_boundaries"] ** (1.0 / self.n_sub)

        # x-space source window on the unified source (terms.epw.source_window etc., plan 2 I.3)
        mask = grid.get("epw_source_mask")
        self.source_mask = None if mask is None or bool(np.all(np.asarray(mask) == 1.0)) else jnp.asarray(mask)
        # unified source coefficient (LightSolver.cpp Sc_srs for the Raman class = (q/m)/(4 W0))
        self.source_coeff = -1j * self.e / (4.0 * self.me * self.w0)
        self.rho_factor = 1.0 - self.w0 / self.wp0
        # k-filter on the pump entering the source (LPSE lw.kFilter, off by default there;
        # terms.epw.source.srs_k_filter / srs_k_filter_scale, see SpectralEPWSolver)
        self.pump_filter_enabled = bool(source_cfg.get("srs_k_filter", False))
        if self.pump_filter_enabled:
            n_min = float(np.min(np.asarray(self.background_density)))
            scale = float(source_cfg.get("srs_k_filter_scale", 1.2))
            max_k0_sq = scale**2 * (self.w0 / self.c) ** 2 * max(1.0 - n_min, 0.0)
            self.E0_filter = jnp.asarray(np.where(k_sq_np > max_k0_sq, 0.0, 1.0))
        else:
            self.E0_filter = jnp.ones_like(self.k_sq)

        # noise on the longitudinal part, in field form: E_k += -i k kick e^{i theta}
        self.noise_enabled = bool(source_cfg.get("noise", False))
        if self.noise_enabled:
            import jax

            # built for the light sub-step at which add_noise applies it, with the selected collision rate
            dt_noise, nu_noise = noise_step(cfg)
            self.noise_kick = jnp.asarray(noise_kick_spectrum(cfg, dt=dt_noise, nu_coll=nu_noise))
            seed = source_cfg.get("noise_seed")
            self.noise_key = jax.random.PRNGKey(int(seed) if seed is not None else np.random.randint(2**20))

        # Raman seed (drivers.E1): the spectral light solver's smooth injector on the transverse
        # components of the combined field (y, and z by the seed polarization, as RamanLight.add_seed),
        # at the combined carrier wp0 -- LPSE's Raman class injects at W1 = wpe in combined mode
        # (LightSolver.cpp:2404-2406)
        self.seed_enabled = "E1" in cfg["drivers"]
        psi = float(cfg["drivers"].get("E1", {}).get("derived", {}).get("polarization", 0.0))
        self.seed_weights = (float(np.cos(psi)), float(np.sin(psi)))
        if self.seed_enabled:
            seed = cfg["drivers"]["E1"]["derived"]
            x_inject = grid["xmax"] - seed["offset"]
            self.i1 = int(np.argmin(np.abs(np.asarray(self.x) - x_inject)))
            self.wpe_sq_i1 = float(self.wp0**2 * self.n_over_env[self.i1, 0])
            if self.wpe_sq_i1 >= self.wp0**2:
                raise ValueError(
                    f"The Raman seed injector at x = {float(self.x[self.i1]):.2f} um sits at density "
                    f"{float(self.background_density[self.i1, 0]):.3f} nc, at or above the envelope density "
                    f"{self.envelope_density} nc where the combined field's light is evanescent. Move the "
                    "injector with drivers.E1.offset, or remove drivers.E1 to run noise-seeded."
                )
            k_seed = float(np.sqrt(self.wp0**2 - self.wpe_sq_i1) / self.c)
            width = seed.get("injector_width", np.pi / k_seed)
            self.seed_profile = jnp.asarray(
                gaussian_injector_profile(np.asarray(self.x), float(self.x[self.i1]), width, self.dx)
            )

        # evolved pump (spectral) with the unified depletion term
        if self.pump_depletion:
            self.E0_source = derived["E0_source"]
            self.linear_coeff0 = 1j * self.w0 / 2.0 * (1.0 - self.wp0**2 / self.w0**2 * self.n_over_env)
            self.detune0 = jnp.exp(self.dt_l * self.linear_coeff0)
            # the pump is LPSE's laser class: its spectral step keeps the anti-aliased band and the light's
            # own cap (terms.light.max_wavenumber), never lw.maxWavenumber (the combined field's cap only,
            # LightSolver.cpp:3689), and zeroes every k > 0 component outside it, the longitudinal part
            # (which the unprojected depletion term feeds) included (LightSolver.cpp:3696-3741); k = 0 is
            # left untouched. As SpectralCoupledLight's pump
            k_pos = np.where(k_sq_np > 0, 1.0, 0.0)
            self.pump_band = jnp.asarray(SpectralRamanLight._light_band(cfg, k_sq_np) * k_pos + (1.0 - k_pos))
            self.prop0 = jnp.exp(-1j * self.dt_l * self.c**2 / (2.0 * self.w0) * self.k_sq) * self.pump_band
            self.depletion_coeff = 1j * self.e / (2.0 * self.me * self.w0)
            rate0, _ = light_absorption_rates(cfg)
            self.absorption_rate0 = rate0
            self.absorb0 = None if rate0 is None else jnp.exp(-rate0 * self.dt_l * self.background_density**2)
            pump = cfg["drivers"]["E0"]["derived"]
            x_inject = grid["xmin"] + pump["offset"]
            self.i0 = int(np.argmin(np.abs(np.asarray(self.x) - x_inject)))
            if bool(np.any(cfg["drivers"]["E0"]["derived"].get("beam_leftward", [False]))):
                raise ValueError("the combined solver's pump injector launches from the x-min face only")
            self.n_src = float(self.background_density[self.i0, 0])
            if self.n_src >= 1.0:
                raise ValueError("The pump injector sits at or above critical density")
            self.pump_turn_on_time = pump["turn_on_time"]
            # LPSE laser.pulseShape: the injected source carries sqrt(shape) (core/pulse.py)
            self.pulse = PulseShape(pump)
            # LPSE KAP bandwidth (core/kap.py), as CoupledLight
            self.kap = KapPhases(
                float(pump.get("kap_bandwidth", 0.0) or 0.0),
                self.w0,
                len(np.atleast_1d(pump.get("beam_fraction", [1.0]))),
                cfg["grid"]["tmax"],
                int(pump.get("kap_seed", 0) or 0),
            )
            # the same injector as the spectral light solver (beams, angles, polarization,
            # profile, KAP, pulse shape)
            self.init_pump_injector(cfg)

    # ------------------------------------------------------------- helpers --

    def project(self, field: Array) -> tuple[Array, Array]:
        """EPW and Raman spectra of a component-last real-space field."""
        return longitudinal_transverse(field, self.kx, self.ky, self.one_over_k_sq)

    def epw_energy(self, field: Array) -> Array:
        """Full-box mean squared longitudinal field, in code field units squared."""
        longitudinal, _ = self.project(field)
        return jnp.sum(jnp.abs(longitudinal) ** 2) / (self.nx * self.ny) ** 2

    def potential(self, E1: Array) -> Array:
        return potential_from_field(E1, self.kx, self.ky, self.one_over_k_sq, self.band)

    def transverse(self, E1: Array) -> Array:
        return transverse_part(E1, self.kx, self.ky, self.one_over_k_sq)

    def unified_source(self, t: float, E0: Array, E1: Array) -> Array:
        """``-i e/(4 me w0) e^{-i dw t} [grad(E0 . E1*) + (1 - w0/wp0) E0 (div E1)*]`` in x-space."""
        E0f = ifft2c(fft2c(E0) * self.E0_filter[..., None])
        # E0 . E1* over every component (E0z E1z* included), its gradient is in-plane
        scalar_k = jnp.fft.fft2(dot_conj(E0f, E1)) * self.band
        grad = jnp.zeros_like(E1)
        grad = grad.at[..., 0].set(jnp.fft.ifft2(1j * self.kx[:, None] * scalar_k))
        grad = grad.at[..., 1].set(jnp.fft.ifft2(1j * self.ky[None, :] * scalar_k))
        rho = jnp.fft.ifft2(1j * k_dot(fft2c(E1), self.kx, self.ky) * self.band)
        term = grad + self.rho_factor * E0f * jnp.conj(rho)[..., None]
        if self.source_mask is not None:
            term = term * self.source_mask[..., None]
        return self.source_coeff * jnp.exp(-1j * self.delta_w * t) * term

    def unified_depletion(self, t: float, E1: Array) -> Array:
        """``i e/(2 me w0) e^{+i dw t} [E1 div E1]`` (unprojected, as LPSE's combined path)."""
        rho = jnp.fft.ifft2(1j * k_dot(fft2c(E1), self.kx, self.ky) * self.band)
        return self.depletion_coeff * jnp.exp(1j * self.delta_w * t) * E1 * rho[..., None]

    def propagate_combined(self, E1: Array, gamma_landau: Array | None = None) -> Array:
        longitudinal_k, transverse_k = self.project(E1)
        exp_l = self.prop_L if gamma_landau is None else self.disp_L * self.epw_damping.factor(self.dt_l, gamma_landau)
        return ifft2c(exp_l[..., None] * longitudinal_k + self.prop_T[..., None] * transverse_k)

    def _noise_potential(self, t: float) -> Array:
        import jax

        step = jnp.round(t / self.dt_l).astype(int)
        key = jax.random.fold_in(self.noise_key, step)
        phases = 2.0 * np.pi * jax.random.uniform(key, (self.nx, self.ny))
        return self.noise_kick * jnp.exp(1j * phases)

    def add_noise(self, t: float, E1: Array) -> Array:
        phi_kick = self._noise_potential(t)
        e_k = fft2c(E1)
        e_k = e_k.at[..., 0].add(-1j * self.kx[:, None] * phi_kick)
        e_k = e_k.at[..., 1].add(-1j * self.ky[None, :] * phi_kick)
        return ifft2c(e_k)

    def _combined_factors(self, dn):
        """Shared XYZ/XY phase and Raman absorption at the local perturbed density."""
        if dn is None:
            return self.detune, self.collisional
        delta = dn * self.iaw_feedback
        detune = self.detune * jnp.exp(-0.5j * self.dt_l * self.wp0 * delta).astype(self.detune.dtype)
        collisional = self.collisional
        if self.nu_raman:
            n_eff = self.n_over_env + delta
            collisional = jnp.exp(-self.nu_raman * self.dt_l * n_eff**2).astype(self.collisional.dtype)
        return detune, collisional

    def advance_xy_substep(
        self, t: float, field: Array, pump: Array, *, noise_stop_ps=None, iaw_density: Array | None = None
    ) -> Array:
        """One light substep for a prescribed in-plane pump.

        Both envelopes have shape (2, nx, ny). Sample the pump at the start
        and the optional (nx, ny) fractional density at the substep midpoint.
        SplitStep.advance_prescribed handles the ion evolution and sampling.
        The optional noise cutoff is exclusive, on the same clock as t.
        """
        if field.shape != (2, self.nx, self.ny) or pump.shape != field.shape:
            raise ValueError("field and pump must both have shape (2, nx, ny)")
        if (
            not self.sources_on
            or self.pump_depletion
            or self.seed_enabled
            or self.evolved_landau
            or self.pump_filter_enabled
            or self.source_mask is not None
            or not isinstance(self.source_mask1, float)
        ):
            raise ValueError(
                "XY requires unmasked combined sources, unfiltered prescribed pump, no seed or evolved Landau"
            )

        kx, ky = self.kx[:, None], self.ky[None, :]
        if iaw_density is not None and iaw_density.shape != (self.nx, self.ny):
            raise ValueError("iaw_density must have shape (nx, ny)")
        detune, collisional = self._combined_factors(iaw_density)
        field = field * (detune * collisional)
        spectrum = jnp.fft.fft2(field)
        rho = jnp.fft.ifft2(1j * (kx * spectrum[0] + ky * spectrum[1]) * self.band)

        # With no source window the gradient can stay in Fourier space. Transform
        # both charge products and the scalar source together over the last two axes.
        dot = pump[0] * field[0].conj() + pump[1] * field[1].conj()
        fx, fy, scalar = jnp.fft.fft2(jnp.stack([pump[0] * rho.conj(), pump[1] * rho.conj(), dot]))
        scalar = scalar * self.band
        grad = jnp.stack([1j * kx * scalar, 1j * ky * scalar])
        coeff = self.dt_l * self.source_coeff * jnp.exp(-1j * self.delta_w * t)
        spectrum = spectrum + coeff * (grad + self.rho_factor * jnp.stack([fx, fy]))

        projection = (kx * spectrum[0] + ky * spectrum[1]) * self.one_over_k_sq
        longitudinal = jnp.stack([kx * projection, ky * projection])
        spectrum = self.prop_L * longitudinal + self.prop_T * (spectrum - longitudinal)

        # The native kick follows propagation and precedes the real-space absorber.
        def kick(z):
            phi = self._noise_potential(t)
            return z + jnp.stack([-1j * kx * phi, -1j * ky * phi])

        if self.noise_enabled:
            spectrum = (
                kick(spectrum) if noise_stop_ps is None else lax.cond(t < noise_stop_ps, kick, lambda z: z, spectrum)
            )
        return jnp.fft.ifft2(spectrum) * self.boundary

    # the pump's time factor (envelope, turn-on, pulse shape), as the light solvers
    pump_time_factor = CoupledLight.pump_time_factor

    # the seed polarization: cos(psi) to y, sin(psi) to z (three-component fields)
    add_seed = RamanLight.add_seed

    def calc_seed_source(self, t: float, seed_args: dict) -> Array:
        """The leftward Raman seed (``drivers.E1``) at the combined carrier ``wp0``: the (nx, ny)
        source added to ``E1_y``."""
        return smooth_seed_source(
            t,
            seed_args,
            w=self.wp0,
            c=self.c,
            x=self.x,
            y=self.y,
            x_inject=self.x[self.i1],
            wpe_sq=self.wpe_sq_i1,
            profile=self.seed_profile,
        )

    def propagate_pump(self, E0: Array) -> Array:
        """The pump's k-space step: the transverse part propagated, the longitudinal part kept, both
        zeroed outside the pump's band (LPSE laser class, ``LightSolver::evolveSpectral``)."""
        return transverse_propagate(E0, self.kx, self.ky, self.one_over_k_sq, self.prop0, self.pump_band)

    # ---------------------------------------------------------------- step --

    def __call__(
        self, t: float, y: dict, driver_args: dict, E0_fn=None, *, noise_stop_ps=None
    ) -> tuple[Array, Array, Array]:
        """Advance over one EPW step. Returns (E0, E1, phi_k).

        ``E0_fn(t)`` gives the prescribed pump when it is not evolved; ``driver_args["E0"]``
        the injector parameters when it is. As in XY, the optional cutoff
        excludes noise at and after noise_stop_ps."""
        E1 = y["E1"]
        E0 = y["E0"]
        # an array (fixed) or timeline.Linear read at each sub-step's middle (LPSE
        # interpolateSourcesInTime, Nelf in LightSolver::calculateScatteringPotential)
        iaw_tl = as_linear(y.get("iaw_density"))

        def x_space_factors(dn):
            """The sub-step's detuning and collisional damping of the combined field and the evolved
            pump at the effective density, the IAW perturbation included through each wave's own
            feedback switch (as RamanLight / CoupledLight): ``(n/n_env + dn f_R)^2`` for the
            combined field, ``(n/nc (1 + dn f_0 n_env/n))^2`` for the pump."""
            detune, collisional = self._combined_factors(dn)
            if not self.pump_depletion:
                return detune, collisional, None, None
            detune0 = self.detune0
            absorb0 = self.absorb0
            if dn is not None:
                detune0 = detune0 * jnp.exp(-1j * self.wp0**2 / (2.0 * self.w0) * dn * self.iaw_feedback0 * self.dt_l)
                if self.absorb0 is not None:
                    n0 = self.background_density * (1.0 + dn * self.iaw_feedback0 / self.n_over_env)
                    absorb0 = jnp.exp(-self.absorption_rate0 * self.dt_l * n0**2)
            return detune, collisional, detune0, absorb0

        fixed = x_space_factors(iaw_tl.new) if iaw_tl.constant else None
        gamma_landau = y["gamma_L"] if self.evolved_landau else None
        pump_args = driver_args.get("E0") if self.pump_depletion else None
        seed_args = driver_args["E1"] if self.seed_enabled else None

        def substep(i, fields):
            E0, E1 = fields
            t_i = t + i * self.dt_l
            if not self.pump_depletion:
                E0 = E0_fn(t_i)
            detune, collisional, detune0, absorb0 = (
                fixed if fixed is not None else x_space_factors(iaw_tl.substep(i, self.n_sub))
            )
            # 1. scattering potential and collisional damping on the combined field
            E1 = E1 * (detune * collisional)[..., None]
            # 2. the unified source (and the pump's x-space step)
            if self.pump_depletion:
                E0 = E0 * detune0[..., None]
                if absorb0 is not None:
                    E0 = E0 * absorb0[..., None]
                if self.sources_on:
                    E0 = E0 + self.dt_l * _masked(self.unified_depletion(t_i, E1), self.source_mask0)
                E0 = E0 + self.dt_l * self.pump_source_for(E0, t_i, pump_args)
            if self.sources_on:
                E1 = E1 + self.dt_l * _masked(self.unified_source(t_i, E0, E1), self.source_mask1)
            if seed_args is not None:
                E1 = self.add_seed(E1, self.dt_l * self.calc_seed_source(t_i, seed_args))
            # 3. k-space propagation with the L/T projector
            E1 = self.propagate_combined(E1, gamma_landau)
            if self.pump_depletion:
                E0 = self.propagate_pump(E0)
            # 4. noise on the longitudinal part
            if self.noise_enabled:
                if noise_stop_ps is None:
                    E1 = self.add_noise(t_i, E1)
                else:
                    E1 = lax.cond(t_i < noise_stop_ps, lambda z: self.add_noise(t_i, z), lambda z: z, E1)
            # 5. absorbing layers
            E1 = E1 * self.boundary[..., None]
            if self.pump_depletion:
                E0 = E0 * self.light_boundary[..., None]
            return (E0, E1)

        E0, E1 = lax.fori_loop(0, self.n_sub, substep, (E0, E1))
        return E0, E1, self.potential(E1)
