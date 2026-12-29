"""Ion-acoustic-wave evolution for the Envelope-2D solver.

The real state variables are the fractional ion density perturbation ``n``
(MATLAB ``Nelf``) and the ion-velocity divergence ``w`` (MATLAB ``W``):

    d w / dt = -laplacian(PP)
    d n / dt = -w

where the ponderomotive potential is

    PP = cs^2 n + Z e^2/(4 me mi) [|E_epw|^2/wp0^2
                                    + |E0|^2/w0^2
                                    + |E1|^2/w_R^2],

``w_R`` the Raman light's carrier: ``w1 = w0 - wp0``, or ``wp0`` with the combined solver, whose
transverse field (the Raman light) is enveloped there.

Two time integrators are available (``terms.iaw.solver``):

``explicit`` (the ``isEvolveIaw`` split-step path of ``m201805_matlabLpse_v11.m``):
kick ``w`` from the potential with the FD Laplacian, apply twice the amplitude
Landau rate and twice the collisional rate to ``w`` (as the spectral path does; the MATLAB
step damped ``n`` by ``1 - nu dt`` instead), drift ``n``; boundary damping acts on ``w``.
Conditionally stable, ``omega_max dt < 2``.

``spectral`` (the original LPSE ``iaw.solver = spectral`` path,
``ZakharovSolver.cpp`` lines 2083-2113): per k-mode the exact solution over
``dt`` of the damped oscillator

    dn/dt = -w,   dw/dt = cs^2 k^2 n - 2 gamma_k w

with ``gamma_k`` the amplitude Landau rate, i.e. with ``beta_k = sqrt(cs^2 k^2 - gamma_k^2)``

    n'  = e^{-gamma dt} [ cos(beta dt) n + sin(beta dt)/beta (gamma n - w) ]
    w'  = e^{-gamma dt} [ cos(beta dt) w + sin(beta dt)/beta (cs^2 k^2 n - gamma w) ]

times the Doppler phase ``e^{-i k . V0 dt}`` of a uniform background flow ``V0``,
followed by the split-step pieces LPSE applies in the same order: collisional
damping ``w' *= e^{-2 nu dt}`` (on the velocity divergence, not on ``n``), the
ponderomotive kick ``w' += dt k^2 PP_k`` (``PP`` without its ``cs^2 n`` part, which
is inside the propagator), and the fluctuation-dissipation noise source on ``w``.
Unconditionally stable and exact for the linear acoustic part at any ``dt``, so
the IAW may also be advanced every ``terms.iaw.stride`` EPW steps as LPSE does.

**Normalisation of the feedback.** The drive above is density-independent, so ``n`` is the
*local* fractional perturbation ``delta n / n_b(x)`` -- LPSE's ``Nelf``. The waves see the
density ``n_b (1 + n)``: in units of the envelope density the perturbation is
``n * n_b / n_env`` (LPSE ``densityPerturbation += Nelf * backgroundDensity``,
``ZakharovSolver::densityUpdateOfE_fft`` and ``LightSolver.cpp:4063``). The MATLAB prototype adds
``Nelf`` to ``n_b / n_env`` directly, which is exact only where ``n_b = n_env``; it is kept as
``terms.iaw.feedback: envelope`` (``iaw_feedback_factor``).
"""

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp

IAW_SOLVERS = ("explicit", "spectral", "fd")
ION_LANDAU_FORMS = ("simplified", "full")


IAW_WAVES = ("epw", "pump", "raman")


def iaw_feedback_factor(cfg: dict, wave: str = "epw"):
    """The factor that turns ``iaw_density`` (the local fraction ``delta n / n_b``) into the
    perturbation ``wave`` (``epw``, ``pump`` or ``raman``) sees in units of the envelope density:
    ``n_b / n_env`` (LPSE, ``terms.iaw.feedback: local``, the default) or 1 (the MATLAB prototype's
    ``n_b / n_env + Nelf``, ``feedback: envelope``); 0 when ``terms.iaw.perturbs.<wave>`` is off
    (LPSE ``{lw|laser|raman}.ionAcousticPerturbations.enable``: that wave's scattering potential and
    absorption then ignore the IAW density). Shape ``(nx, ny)`` or a scalar."""
    iaw = cfg["terms"].get("iaw") or {}
    mode = str(iaw.get("feedback", "local"))
    if mode not in ("local", "envelope"):
        raise ValueError(f"terms.iaw.feedback must be local or envelope, got {mode!r}")
    if wave not in IAW_WAVES:
        raise ValueError(f"iaw_feedback_factor: wave must be one of {IAW_WAVES}, got {wave!r}")
    if iaw.get("active", False) and not bool((iaw.get("perturbs") or {}).get(wave, True)):
        return 0.0
    if not iaw.get("active", False) or mode == "envelope":
        return 1.0
    return jnp.asarray(np.asarray(cfg["grid"]["background_density"]) / float(cfg["units"]["envelope density"]))


def iaw_noise_band(cfg: dict, k_sq: np.ndarray, band: np.ndarray) -> np.ndarray:
    """LPSE's IAW noise support (``IawSolver::addNoise``, ``IawSolver.cpp:2570-2582``): the disc
    ``|k| < (1 - antiAliasing.range) pi / h`` of the EPW grid (``grid.low_pass_filter * pi / dx``), ``k != 0``,
    within the retained IAW ``band`` (the anti-aliasing mask and ``terms.iaw.max_wavenumber``). Every IAW
    solver draws its noise here and zeroes ``div v`` outside it while the noise is on (LPSE's spectral and fd
    paths both call ``addNoise``), so the thermal source is isotropic and the same for every solver; with
    ``grid.dealias: rectangular`` and ``dx = dy`` the rectangle's corners hold ``4/pi - 1`` = 27 % more modes.
    ``k_sq``: the solver's ``k^2`` grid; boolean, FFT order."""
    lpf = float(cfg["grid"].get("low_pass_filter", 1.0))
    # adept reads a non-positive low_pass_filter as no cutoff (helpers.get_solver_quantities)
    k_noise = lpf * np.pi / float(cfg["grid"]["dx"]) if lpf > 0.0 else np.inf
    k_sq = np.asarray(k_sq)
    return (np.sqrt(k_sq) < k_noise) & (k_sq > 0.0) & np.asarray(band, dtype=bool)


def _Q_kev(value) -> float:
    from adept._lpse2d_cpp.helpers import _Q

    return float(_Q(value).to("keV").value)


def ion_landau_rate(cfg: dict, k_sq: np.ndarray) -> np.ndarray:
    """Amplitude ion Landau damping rate ``gamma_k`` (1/ps) for every k mode.

    ``terms.iaw.damping.landau_form: simplified`` (default; LPSE ``isSimplified``):
    ``gamma = landau * cs * |k|``.

    ``full``: the Z-generalized Krall & Trivelpiece expression (p. 390) used by LPSE's
    IAW solver (``IawSolver.cpp``, modified by J. Palastro for the effective ionization
    state), with ``eta = 1 + 3 Ti/(Z Te)``, ``M = (mi/me)/(eta Z)``, ``L = 1 + k^2 lambda_D^2``:

        W_i = W_r sqrt(pi/8) L^{-3/2} [ (3/(eta-1))^{3/2} exp(-(3/(eta-1))/(2L)) + sqrt(1/(eta M)) ],
        W_r = cs |k| / sqrt(L),

    ``W_i`` being the damping rate of the velocity divergence, twice the amplitude rate.
    """
    derived = cfg["units"]["derived"]
    iaw = cfg["terms"]["iaw"]
    damping = iaw["damping"]
    cs = derived["cs"]
    k = np.sqrt(np.asarray(k_sq))
    form = str(damping.get("landau_form", "simplified"))
    if form == "simplified":
        return float(damping["landau"]) * cs * k
    if form != "full":
        raise ValueError(f"terms.iaw.damping.landau_form must be one of {ION_LANDAU_FORMS}, got {form!r}")

    from astropy.units import Quantity as _Q

    te = _Q(cfg["units"]["reference electron temperature"]).to("keV").value
    ti = _Q(cfg["units"]["reference ion temperature"]).to("keV").value
    z = float(cfg["units"]["ionization state"])
    mi_over_me = derived["mi"] / derived["me"]
    eta = 1.0 + 3.0 * ti / (z * te)
    big_m = mi_over_me / (eta * z)
    lambda_d_sq = derived["vte_sq"] / derived["wp0"] ** 2
    big_l = 1.0 + k_sq * lambda_d_sq
    w_r = cs * k / np.sqrt(big_l)
    three_over = 3.0 / (eta - 1.0)
    w_i = (
        w_r
        * np.sqrt(np.pi / 8.0)
        / big_l**1.5
        * (three_over**1.5 * np.exp(-0.5 * three_over / big_l) + np.sqrt(1.0 / (eta * big_m)))
    )
    return 0.5 * w_i


def initial_iaw_state(cfg: dict) -> dict[str, np.ndarray]:
    """Zero ion fields shared by the full module and prescribed combined scans."""
    state = {}
    if cfg["terms"].get("iaw", {}).get("active", False):
        iaw_shape = (cfg["grid"]["nx"], cfg["grid"]["ny"])
        state["iaw_density"] = np.zeros(iaw_shape, dtype=np.float64)
        state["iaw_velocity_divergence"] = np.zeros(iaw_shape, dtype=np.float64)
        iaw_cfg = cfg["terms"]["iaw"]
        if int(iaw_cfg.get("stride", 1) or 1) > 1:
            # the density at the start of the current IAW step, which the waves interpolate
            # from in the EPW steps between IAW updates (LPSE Nelf_old)
            state["iaw_density_old"] = np.zeros(iaw_shape, dtype=np.float64)
        s_fd = int(iaw_cfg.get("super_samples", 2)) if str(iaw_cfg.get("solver", "spectral")) == "fd" else 1
        if s_fd > 1:
            # the fd solver's super-sampled fields (plan 2 I.1)
            from adept._lpse2d_cpp.core.iaw_fd import FD_STATE_KEYS

            fine = (s_fd * iaw_shape[0], s_fd * iaw_shape[1] if iaw_shape[1] > 1 else 1)
            state[FD_STATE_KEYS[0]] = np.zeros(fine, dtype=np.float64)
            state[FD_STATE_KEYS[1]] = np.zeros(fine, dtype=np.float64)
    return state


class IonAcousticWave:
    """Advance the ion-acoustic density and velocity-divergence fields."""

    def __init__(self, cfg: dict):
        grid = cfg["grid"]
        derived = cfg["units"]["derived"]
        iaw = cfg["terms"]["iaw"]

        self.solver = str(iaw.get("solver", "spectral"))
        if self.solver not in IAW_SOLVERS:
            raise ValueError(f"terms.iaw.solver must be one of {IAW_SOLVERS}, got {self.solver!r}")
        self.stride = int(iaw.get("stride", 1) or 1)
        if self.stride < 1:
            raise ValueError("terms.iaw.stride must be a positive integer")
        # x-space window on the ponderomotive drive, squared (plan 2 I.3); 1.0 when none
        mask = grid.get("iaw_source_mask")
        self.source_mask_sq = 1.0 if mask is None or bool(np.all(np.asarray(mask) == 1.0)) else jnp.asarray(mask) ** 2
        self.source_mask = 1.0 if isinstance(self.source_mask_sq, float) else jnp.asarray(mask)
        # terms.iaw.t_start / t_stop (ps): the IAW step only acts inside this interval (LPSE
        # iaw.startEvolvingTime / stopEvolvingTime); None means unbounded
        self.t_start = float(iaw["t_start"]) if iaw.get("t_start") is not None else None
        self.t_stop = float(iaw["t_stop"]) if iaw.get("t_stop") is not None else None
        if self.stride > 1 and self.solver == "explicit":
            # the fd solver sub-cycles its IAW step to its own stability limit (iaw_fd.FDIonAcoustic)
            raise ValueError(
                "terms.iaw.stride > 1 requires terms.iaw.solver: spectral or fd (the explicit step is not stable)"
            )

        self.dt = grid["dt"] * self.stride
        self.dx = grid["dx"]
        self.dy = grid["dy"]
        self.nx = grid["nx"]
        self.ny = grid["ny"]
        self.kx = grid["kx"]
        self.ky = grid["ky"]
        self.k_sq = self.kx[:, None] ** 2 + self.ky[None, :] ** 2
        # the IAW's own band: the anti-aliased band and terms.iaw.max_wavenumber, not the EPW's cap
        self.filter = grid.get("iaw_low_pass_filter_grid", grid["low_pass_filter_grid"]) * grid["zero_mask"]
        # the same band with k = 0 kept: the fd solver's restriction to the EPW grid (its mean is the
        # average control's, LPSE forceAverageToZero, off with thermal filamentation)
        self.restriction_band = jnp.asarray(
            np.where(
                np.asarray(self.k_sq) > 0.0,
                np.asarray(grid.get("iaw_low_pass_filter_grid", grid["low_pass_filter_grid"])) > 0.0,
                1.0,
            ).astype(np.float64)
        )
        self.boundary = grid["iaw_absorbing_boundaries"]

        self.cs = derived["cs"]
        self.wp0 = derived["wp0"]
        self.w0 = derived["w0"]
        self.w1 = derived["w1"]
        # the combined solver's field is the Raman class with carrier wp0 and carries the EPW as its
        # longitudinal part (LightSolver.cpp:2405-2420): the drive and the heating take the whole
        # field at wp0 and no separate EPW term (IawSolver.cpp:211-217; ZakharovSolver.cpp
        # getThermalFilamentationSource, thermalFil.lw only without the combined solver)
        self.combined = cfg["terms"]["epw"].get("solver", "separate") == "combined"
        self.w_raman = self.wp0 if self.combined else self.w1
        self.ponderomotive_prefactor = (
            cfg["units"]["ionization state"] * derived["e"] ** 2 / (4.0 * derived["me"] * derived["mi"])
        )
        self._init_thermal_filamentation(cfg)
        # the ponderomotive drive's channels (LPSE iaw.sourceTerm.{lw|laser|raman}.enable) and the
        # waves the IAW density feeds back into ({lw|laser|raman}.ionAcousticPerturbations.enable)
        drive_cfg = iaw.get("drive") or {}
        self.drive_on = {w: bool(drive_cfg.get(w, True)) for w in IAW_WAVES}
        perturbs_cfg = iaw.get("perturbs") or {}
        if cfg["terms"]["epw"].get("solver", "separate") == "combined":
            # LPSE: the combined field is both the EPW and the Raman light (LightSolver.cpp:1158,
            # IawSolver.cpp:211-216)
            if bool(perturbs_cfg.get("epw", True)) != bool(perturbs_cfg.get("raman", True)):
                raise ValueError("terms.iaw.perturbs: epw and raman must agree with the combined solver (LPSE)")
            if self.drive_on["epw"] != self.drive_on["raman"]:
                raise ValueError("terms.iaw.drive: epw and raman must agree with the combined solver (LPSE)")

        damping = iaw["damping"]
        k_sq_np = np.asarray(self.k_sq)
        self.landau_rate = jnp.asarray(ion_landau_rate(cfg, k_sq_np))
        self.nu_coll = float(damping["collisions"])
        # every solver damps w = div v by e^{-2 nu dt} (LPSE), so nu is the amplitude damping rate of
        # the wave, the rate the noise's fluctuation-dissipation balance assumes (the MATLAB explicit
        # step damped n by (1 - nu dt), i.e. the amplitude at nu / 2)
        self.collisional_w_factor = float(np.exp(-2.0 * self.nu_coll * self.dt))
        self.max_density_perturbation = iaw["max_density_perturbation"]

        # uniform background flow (Mach number along x, y) -> Doppler phase in the propagator;
        # the fd solver takes a profile too (a mapping; iaw_fd.flow_profile)
        flow = iaw.get("flow")
        if flow is None:
            self.flow = None
        elif self.solver == "fd":
            self.flow = flow
        else:
            if self.solver != "spectral" or isinstance(flow, dict):
                raise ValueError(
                    "a uniform terms.iaw.flow requires terms.iaw.solver: spectral; a profile the fd solver"
                )
            self.flow = np.asarray(flow, dtype=np.float64) * self.cs
            if self.flow.shape != (2,):
                raise ValueError("terms.iaw.flow must be [Mach_x, Mach_y]")

        if self.solver == "spectral":
            gamma = np.asarray(self.landau_rate)
            omega_sq = self.cs**2 * k_sq_np
            # beta may be imaginary for over-damped modes (gamma > cs k): the complex
            # cos/sin form below is the exact solution in both regimes
            beta = np.sqrt((omega_sq - gamma**2).astype(np.complex128))
            beta_safe = np.where(np.abs(beta) > 0.0, beta, 1.0)
            cos_b = np.cos(beta * self.dt)
            sin_over_b = np.where(np.abs(beta) > 0.0, np.sin(beta * self.dt) / beta_safe, self.dt)
            phase = -1j * (k_sq_np * 0.0)
            if self.flow is not None:
                kx_np, ky_np = np.asarray(self.kx)[:, None], np.asarray(self.ky)[None, :]
                phase = -1j * (kx_np * self.flow[0] + ky_np * self.flow[1])
            coeff = np.exp((-gamma + phase) * self.dt)
            # propagator matrix on (n_k, w_k)
            self.p_nn = jnp.asarray(coeff * (cos_b + sin_over_b * gamma))
            self.p_nw = jnp.asarray(-coeff * sin_over_b)
            self.p_wn = jnp.asarray(coeff * sin_over_b * omega_sq)
            self.p_ww = jnp.asarray(coeff * (cos_b - sin_over_b * gamma))

        # IAW noise (LPSE IawSolver::addNoise): random-phase source on the velocity
        # divergence with the fluctuation-dissipation amplitude
        #     A N sqrt(exp(2 dt (gamma_k + nu)) - 1)
        # on LPSE's noise disc (iaw_noise_band), outside which div v is zeroed while the noise is on;
        # LPSE refuses it without damping and adds none for A <= 0 (IawSolver.cpp:2553)
        amplitude = float(iaw.get("noise_amplitude", 1.0))
        self.noise_enabled = bool(iaw.get("noise", False)) and amplitude > 0.0
        if self.noise_enabled:
            total = np.asarray(self.landau_rate) + self.nu_coll
            band = iaw_noise_band(cfg, k_sq_np, np.asarray(self.filter) > 0.0)
            if not np.any(total[band] > 0.0):
                raise ValueError("terms.iaw.noise requires IAW damping (landau and/or collisions)")
            kick = amplitude * float(self.nx * self.ny) * np.sqrt(np.expm1(2.0 * self.dt * total))
            self.noise_kick = jnp.asarray(np.where(band, kick, 0.0))
            self.noise_band = jnp.asarray(band.astype(np.float64))
            seed = iaw.get("noise_seed")
            self.noise_key = jax.random.PRNGKey(int(seed) if seed is not None else 271828)
        else:
            self.noise_kick = None

        # the finite-difference solver with flow profiles (plan 2 I.1 / I.2); built last, it reads
        # the damping and noise set up above
        if self.solver == "fd":
            from adept._lpse2d_cpp.core.iaw_fd import FDIonAcoustic

            self.fd = FDIonAcoustic(self, cfg)
        else:
            self.fd = None

    def _init_thermal_filamentation(self, cfg: dict) -> None:
        """LPSE ``thermalFil.{laser,raman,lw}`` (``ZakharovSolver::getThermalFilamentationSource``):
        inverse-bremsstrahlung heating by the spatially varying part of each wave's intensity,
        balanced by Spitzer heat conduction, drives the ion flow through the electron pressure:

            d(div v)/dt += K_w (n/n_c,w)^2 X_w   (light),   K_lw (n / n_env) X_lw   (EPW)

        with ``X_w = |E_w|^2 - <|E_w|^2>`` (the average weighted by the IAW source window),
        ``K_w = Z (2 nu_w) / (8 pi m_i kappa')`` in code units (``nu_w`` the wave's amplitude
        absorption rate at its critical density, ``nu_coll`` for the EPW), ``kappa'`` the Spitzer
        conductivity with LPSE's electron-ion Coulomb logarithm and ``n = n_b (1 + Nelf)`` the total
        density. ``nonlocal: true`` adds LPSE's term
        ``n^(2/3) Lambda^(4/3) F^-1[|k|^(4/3) F[sum_w K_w X_w RR / n_c,w^2]]`` (cgs densities and k,
        ``Lambda = 30 (k_B T_e)^2 / (4 pi e^4 sqrt(Z+1) ln Lambda_ee)``, the IAW band only), which is
        ``(k lambda_nl)^(4/3)`` times the local term at uniform density. The local term carries the
        IAW source mask squared (window ``RR`` twice, injectors, absorbers), the non-local one ``RR``
        inside the transform and the mask after it, as LPSE. LPSE leaves the pre-sum's modes outside
        the IAW band unmultiplied (in its ZAK units); they are dropped here."""
        tf = cfg["terms"]["iaw"].get("thermal_filamentation") or {}
        self.thermal_waves = [w for w in ("laser", "raman", "lw") if tf.get(w, False)]
        if self.combined and "lw" in self.thermal_waves:
            # LPSE: thermalFil.lw acts only without the combined solver, whose field (thermalFil.raman)
            # carries the EPW
            self.thermal_waves.remove("lw")
            print("NOTE: terms.iaw.thermal_filamentation.lw is ignored with the combined solver (LPSE); use raman")
        if not self.thermal_waves:
            return
        derived = cfg["units"]["derived"]
        units = cfg["units"]
        from adept._lpse2d_cpp.core.raman import light_absorption_rates

        rate0, rate1 = light_absorption_rates(cfg)
        z = float(units["ionization state"])
        te_kev = float(derived.get("Te", 0.0)) or float(_Q_kev(units["reference electron temperature"]))
        # cgs constants
        e_cgs, me_cgs, kb_cgs = 4.8032068e-10, 9.10938291e-28, 1.380649e-16
        te_k = te_kev * 1.0e3 * 1.16045e4
        te_ev = te_kev * 1.0e3
        lambda_um = 2.0 * np.pi * derived["c"] / derived["w0"]
        nc_cgs = 1.1148e21 / lambda_um**2
        n_env = float(units["envelope density"])
        # LPSE's Coulomb logarithms (ParameterManager.cpp:1466-1481, NRL at the envelope density No)
        no_cgs = n_env * nc_cgs
        if te_kev < 0.01 * z**2:
            log_ei = 22.8487 - np.log(np.sqrt(no_cgs) * z / te_ev**1.5)
        else:
            log_ei = 24.0 - np.log(np.sqrt(no_cgs) / te_ev)
        log_ee = 23.5 - np.log(np.sqrt(no_cgs) * te_ev**-1.25) - np.sqrt(1.0e-5 + (np.log(te_ev) - 2.0) ** 2 / 16.0)
        log_ei, log_ee = max(2.0, float(log_ei)), max(2.0, float(log_ee))
        self.thermal_log_ei, self.thermal_log_ee = log_ei, log_ee
        g_factor = 1.0 / (1.0 + 3.3 / z)
        kappa = (8.0 / np.pi) ** 1.5 * g_factor * (kb_cgs * te_k) ** 2.5 / (z * e_cgs**4 * np.sqrt(me_cgs) * log_ei)
        kappa *= float(tf.get("conductivity_multiplier", 1.0))
        mi_cgs = derived["mi"] * derived["massScale"]
        field_scale = float(derived["fieldScale"])  # statV/cm per code field unit
        # d(div v)/dt [1/s^2] = Z nu(n)[1/s] |E|^2_cgs / (8 pi m_i kappa'); -> 1/ps^2 per code |E|^2
        base = z * field_scale**2 / (8.0 * np.pi * mi_cgs * kappa) * 1.0e-24 * 1.0e12  # per (1/ps rate)
        # wave -> (K_w, critical density / n_c, density power)
        self.thermal_terms = {}
        if "laser" in self.thermal_waves:
            if rate0 is None:
                raise ValueError("terms.iaw.thermal_filamentation.laser needs terms.light.absorption")
            self.thermal_terms["laser"] = (base * 2.0 * rate0, 1.0, 2)
        if "raman" in self.thermal_waves:
            if rate1 is None:
                raise ValueError("terms.iaw.thermal_filamentation.raman needs terms.light.absorption")
            nc1 = (self.w_raman / derived["w0"]) ** 2  # the Raman class's critical density (n_env combined)
            self.thermal_terms["raman"] = (base * 2.0 * rate1, nc1, 2)
        if "lw" in self.thermal_waves:
            nu_coll = float(derived.get("nu_coll", 0.0))
            if nu_coll <= 0.0:
                raise ValueError("terms.iaw.thermal_filamentation.lw needs terms.epw.damping.collisions")
            self.thermal_terms["lw"] = (base * 2.0 * nu_coll, n_env, 1)
        self.thermal_nc_cgs = nc_cgs
        self.thermal_background = jnp.asarray(cfg["grid"]["background_density"])
        grid = cfg["grid"]
        window = np.asarray(grid.get("iaw_window", np.ones((self.nx, self.ny))), dtype=np.float64)
        self.thermal_window = jnp.asarray(window)
        self.thermal_window_sum = float(np.sum(window))
        if self.thermal_window_sum <= 0.0:
            raise ValueError("terms.iaw.source_window leaves no weight for the thermal-filamentation averages")
        self.thermal_nonlocal = bool(tf.get("nonlocal", tf.get("nonlocal_", False)))
        if self.thermal_nonlocal:
            big_lambda = 30.0 * (kb_cgs * te_k) ** 2 / (4.0 * np.pi * e_cgs**4 * np.sqrt(z + 1.0) * log_ee)
            k_cgs = np.sqrt(np.asarray(self.k_sq)) * 1.0e4
            band = np.asarray(self.filter) > 0.0
            self.thermal_k_factor = jnp.asarray(np.where(band, (big_lambda * k_cgs) ** (4.0 / 3.0), 0.0))
        print(
            f"IAW thermal filamentation on ({', '.join(self.thermal_waves)}, nonlocal={self.thermal_nonlocal}; "
            f"ln Lambda_ei {log_ei:.2f}, ln Lambda_ee {log_ee:.2f})"
        )

    def thermal_filamentation_source(self, phi_k: Array, E0: Array, E1: Array, density: Array | None = None) -> Array:
        """The heating source on the velocity divergence (1/ps^2), x-space, with the IAW source mask
        applied as LPSE (see ``_init_thermal_filamentation``); zero when off. ``density``: the IAW
        density perturbation Nelf, so that the total density is ``n_b (1 + Nelf)``."""
        if not self.thermal_waves:
            return jnp.zeros((self.nx, self.ny))
        n_tot = self.thermal_background if density is None else self.thermal_background * (1.0 + density)
        local = jnp.zeros((self.nx, self.ny))
        pre = jnp.zeros((self.nx, self.ny))
        for wave, (k_w, nc_w, power) in self.thermal_terms.items():
            if wave == "laser":
                e_sq = jnp.sum(jnp.abs(E0) ** 2, axis=-1)
            elif wave == "raman":
                e_sq = jnp.sum(jnp.abs(E1) ** 2, axis=-1)
            else:
                ex, ey = self.epw_fields(phi_k)
                e_sq = jnp.abs(ex) ** 2 + jnp.abs(ey) ** 2
            x_w = e_sq - jnp.sum(e_sq * self.thermal_window) / self.thermal_window_sum
            local = local + k_w * (n_tot / nc_w) ** power * x_w
            if self.thermal_nonlocal:
                pre = pre + k_w * x_w / (nc_w * self.thermal_nc_cgs) ** 2
        source = local * self.source_mask_sq
        if self.thermal_nonlocal:
            nl = jnp.real(jnp.fft.ifft2(self.thermal_k_factor * jnp.fft.fft2(pre * self.thermal_window)))
            source = source + (n_tot * self.thermal_nc_cgs) ** (2.0 / 3.0) * nl * self.source_mask
        return source

    def laplacian(self, field: Array) -> Array:
        """Second-order periodic finite-difference Laplacian used by MATLAB."""
        lap = (jnp.roll(field, -1, axis=0) - 2.0 * field + jnp.roll(field, 1, axis=0)) / self.dx**2
        if self.ny > 1:
            lap = lap + (jnp.roll(field, -1, axis=1) - 2.0 * field + jnp.roll(field, 1, axis=1)) / self.dy**2
        return lap

    def epw_fields(self, phi_k: Array) -> tuple[Array, Array]:
        """Return the real-space EPW electric-field envelopes from ``phi_k``."""
        ex = jnp.fft.ifft2(-1j * self.kx[:, None] * phi_k)
        ey = jnp.fft.ifft2(-1j * self.ky[None, :] * phi_k)
        return ex, ey

    def ponderomotive_drive(self, phi_k: Array, E0: Array, E1: Array, masked: bool = True) -> Array:
        """The EPW/pump/Raman part of the ponderomotive potential (no acoustic term), times the
        square of the IAW source window when ``masked`` (the MATLAB explicit path; the LPSE solvers
        mask the Laplacian instead, ``drive_laplacian``)."""
        # LPSE iaw.sourceTerm.{lw|laser|raman}.enable gate each term (getPonderomotivePotential)
        drive = 0.0
        if self.drive_on["epw"] and not self.combined:
            ex, ey = self.epw_fields(phi_k)
            drive = drive + (jnp.abs(ex) ** 2 + jnp.abs(ey) ** 2) / self.wp0**2
        if self.drive_on["pump"]:
            drive = drive + jnp.sum(jnp.abs(E0) ** 2, axis=-1) / self.w0**2
        if self.drive_on["raman"]:
            # with the combined solver E1 is the whole field (Raman light + EPW, cross term included)
            drive = drive + jnp.sum(jnp.abs(E1) ** 2, axis=-1) / self.w_raman**2
        mask = self.source_mask_sq if masked else 1.0
        return jnp.zeros((self.nx, self.ny)) + self.ponderomotive_prefactor * drive * mask

    def drive_laplacian(self, phi_k: Array, E0: Array, E1: Array) -> Array:
        """``E2 = k^2 PP`` in x-space with the source suppression applied after the Laplacian, the
        window squared (LPSE ``getPonderomotivePotential``: ``pp *= K^2``, then
        ``suppressSourceInSpecificRegions(pp, false, true)``: injectors, ``restrictRange``^2,
        absorbing regions; ``terms.iaw.source_window``, plan 2 I.3)."""
        pp_k = jnp.fft.fft2(self.ponderomotive_drive(phi_k, E0, E1, masked=False))
        return jnp.real(jnp.fft.ifft2(self.k_sq * pp_k)) * self.source_mask_sq

    def ponderomotive_potential(self, phi_k: Array, E0: Array, E1: Array, density: Array) -> Array:
        """Build the acoustic plus EPW/pump/Raman ponderomotive potential."""
        return self.cs**2 * density + self.ponderomotive_drive(phi_k, E0, E1)

    def get_noise(self, t: float) -> Array:
        step = jnp.round(t / self.dt).astype(int)
        key = jax.random.fold_in(self.noise_key, step)
        phases = 2.0 * np.pi * jax.random.uniform(key, (self.nx, self.ny))
        return self.noise_kick * jnp.exp(1j * phases)

    def _explicit_step(self, t: float, y: dict[str, Array]) -> tuple[Array, Array]:
        potential = self.ponderomotive_potential(y["epw"], y["E0"], y["E1"], y["iaw_density"])

        velocity_divergence = y["iaw_velocity_divergence"] - self.dt * self.laplacian(potential)
        if self.thermal_waves:
            velocity_divergence = velocity_divergence + self.dt * self.thermal_filamentation_source(
                y["epw"], y["E0"], y["E1"], y["iaw_density"]
            )
        velocity_k = jnp.fft.fft2(velocity_divergence)
        velocity_k = velocity_k * jnp.exp(-2.0 * self.landau_rate * self.dt) * self.collisional_w_factor * self.filter
        if self.noise_enabled:
            velocity_k = (velocity_k + self.get_noise(t)) * self.noise_band
        velocity_divergence = jnp.real(jnp.fft.ifft2(velocity_k)) * self.boundary

        density = y["iaw_density"] - self.dt * velocity_divergence
        return density, velocity_divergence

    def _spectral_step(self, t: float, y: dict[str, Array]) -> tuple[Array, Array]:
        n_k = jnp.fft.fft2(y["iaw_density"])
        w_k = jnp.fft.fft2(y["iaw_velocity_divergence"])

        # exact damped-oscillator propagator with the flow Doppler phase
        n_new = self.p_nn * n_k + self.p_nw * w_k
        w_new = self.p_wn * n_k + self.p_ww * w_k

        # split-step pieces in LPSE's order: collisions on div v, ponderomotive kick, noise
        w_new = w_new * self.collisional_w_factor
        if isinstance(self.source_mask_sq, float):
            drive_k = self.k_sq * jnp.fft.fft2(self.ponderomotive_drive(y["epw"], y["E0"], y["E1"]))
        else:
            drive_k = jnp.fft.fft2(self.drive_laplacian(y["epw"], y["E0"], y["E1"]))
        w_new = w_new + self.dt * drive_k
        if self.thermal_waves:
            w_new = w_new + self.dt * jnp.fft.fft2(
                self.thermal_filamentation_source(y["epw"], y["E0"], y["E1"], y["iaw_density"])
            )
        if self.noise_enabled:
            # LPSE addNoise zeroes div v (not Nelf) outside the noise disc (IawSolver.cpp:2606)
            w_new = (w_new + self.get_noise(t)) * self.noise_band

        n_new = n_new * self.filter
        w_new = w_new * self.filter
        density = jnp.real(jnp.fft.ifft2(n_new))
        velocity_divergence = jnp.real(jnp.fft.ifft2(w_new)) * self.boundary
        return density, velocity_divergence

    def _fd_step(self, t: float, y: dict[str, Array]) -> dict[str, Array]:
        """The FD solver on the (super-sampled) fine grid; returns the state entries it owns."""
        from adept._lpse2d_cpp.core.iaw_fd import FD_STATE_KEYS, downsample, upsample

        fd = self.fd
        fine = fd.s > 1
        n = y[FD_STATE_KEYS[0]] if fine else y["iaw_density"]
        w = y[FD_STATE_KEYS[1]] if fine else y["iaw_velocity_divergence"]
        # E2 = -lap(PP) = k^2 PP formed on the EPW grid (+ the thermal-filamentation source), then
        # interpolated to the fine grid (ZakharovSolver::getPonderomotivePotential(pp, false),
        # advanceNelfAndDivV_fd); the same k^2 drive as the spectral step
        e2 = self.drive_laplacian(y["epw"], y["E0"], y["E1"])
        if self.thermal_waves:
            e2 = e2 + self.thermal_filamentation_source(y["epw"], y["E0"], y["E1"], y["iaw_density"])
        n, w = fd.step(t, n, w, upsample(e2, fd.s))

        # the coarse fields the light, the EPW and the saves see keep only the IAW band (PR #378
        # review; the fine density is never masked, as LPSE's isAntiAliasNelf = false, and its coarse
        # transfer there is point sampling -- adept masks the restriction like the spectral solver)
        def restrict(f):
            return jnp.real(jnp.fft.ifft2(jnp.fft.fft2(downsample(f, fd.s)) * self.restriction_band))

        out = {"iaw_density": restrict(n), "iaw_velocity_divergence": restrict(w)}
        if fine:
            out[FD_STATE_KEYS[0]], out[FD_STATE_KEYS[1]] = n, w
        return out

    def __call__(self, y: dict[str, Array], t: float = 0.0) -> dict[str, Array]:
        """Advance one IAW step (of length ``stride * grid.dt``) and return the full state."""
        if self.solver == "fd":
            return {**y, **self._fd_step(t, y)}
        if self.solver == "spectral":
            density, velocity_divergence = self._spectral_step(t, y)
        else:
            density, velocity_divergence = self._explicit_step(t, y)

        if self.max_density_perturbation is not None:
            density = jnp.clip(
                density,
                -self.max_density_perturbation,
                self.max_density_perturbation,
            )

        return {
            **y,
            "iaw_density": density,
            "iaw_velocity_divergence": velocity_divergence,
        }
