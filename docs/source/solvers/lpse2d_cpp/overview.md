# LPSE 2D — JAX Port of C++ LPSE

Select this implementation with **`solver: lpse-2d`**. It lives in
`adept._lpse2d_cpp`, exposed through `adept.lpse2d_cpp`, and contains the core C++
parity work from PR #372 (source revision `a62b52c93b4a40e7fe9a57346569f207d66e4a7d`).
The additional physics and parity tooling in PR #378 remain a follow-up.

The existing **`solver: envelope-2d`** continues to use `adept.lpse2d` and the
entire existing implementation in `adept._lpse2d`. Its configurations, defaults,
stepping, diagnostics and tests are unchanged by this split. Switching the
top-level key opts into the port's conventions; it does not promise identical
results. The two implementations do not import each other's solver code.

## Select the physics

Within `lpse-2d`, choose the formulation and source terms independently of the
top-level solver key:

| Physics | `terms.epw.solver` | `terms.epw.source.tpd` | `terms.epw.source.srs` |
|---|---|---|---|
| TPD only, in 2D | `separate` | `true` | `false` |
| SRS only, in 2D | `separate` | `false` | `true` |
| Coupled TPD + SRS | `combined` | `true` | `true` |

`separate` is the port's separate-equation formulation. The legacy implementation
is selected only by `envelope-2d`. The combined formulation requires both sources
on or both off and `terms.light.solver: spectral`; it supports either prescribed
or evolved pumps. Use a y extent resolving more than one cell for 2D; `ny = 1`
is quasi-1D.

For example, the physics selection for a TPD-only deck is:

```yaml
solver: lpse-2d
terms:
  epw:
    solver: separate
    source:
      tpd: true
      srs: false
```

The solver defaults to the C++ TPD source, LPSE's thermal EPW noise
(`terms.epw.source.noise_model: thermal`) and LPSE's exponential absorbers
(`grid.boundary_profile: exp`); see "Defaults changed against the 11-02 port" below for every
default that differs from the first `_lpse2d_cpp` release. The LPSE deck translator selects the
LPSE conventions.

Example decks live in `configs/lpse-2d/`. To run one:

```bash
uv run run.py --cfg configs/lpse-2d/tpd
```

## Equations and Quantities

These equations model the evolution and interaction of the complex envelopes of light waves and plasma waves. This is faster than modeling the plasma waves using a fluid or kinetic solver along with modeling the light waves.

### Note on Pump Depletion

One can solve these equations with or without "pump depletion". "Pump depletion" is the effect of the plasma waves on the light waves. By default the pump is prescribed analytically (an external driver for the plasma waves), which is adequate below the absolute instability threshold; above it the plasma-wave and Raman fields grow without bound because nothing depletes the pump.

Setting `terms.light.pump_depletion: true` evolves the pump `E0` with the selected light solver and a boundary injector. The separate formulation supports finite-difference or spectral light; the combined formulation requires spectral light. Every active instability contributes its reciprocal pump term:

- SRS contributes $-i e/(4 \omega_1 m_e) (\nabla^2 \phi) \mathbf{E}_1$.
- TPD contributes $i e/(4 \omega_0 m_e) e^{i(\omega_0-2\omega_{p0})t} E_{h,y}\nabla\!\cdot\!\mathbf{E}_h$ to the y-polarized pump. This is the discrete reciprocal of the existing TPD source and conserves $\int[|E_0|^2+(\omega_{p0}/\omega_0)|\mathbf{E}_h|^2]$ for the coupling terms alone.

Both terms are included when TPD and SRS are enabled together. Dynamic pump evolution enables true transmission/absorption diagnostics and provides the physical saturation channel needed above threshold.

The LASY speckle driver currently supplies a prescribed transverse profile. It cannot be
combined with pump depletion; speckled broadband TPD is available with a prescribed pump.

### SRS diagnostics

With `terms.epw.source.srs` on, the default time series includes OSIRIS-comparable channels (fields converted to $m_e c \omega_0/e$, lengths to $c/\omega_0$, fluxes normalized to the nominal incident flux):

| series | meaning | OSIRIS scan2 counterpart |
|---|---|---|
| `epw_energy` | $\frac{1}{4}\,dx \sum_x \langle\|E_{epw}\|^2\rangle_y$ (cycle-averaged field energy) | `W(t) = 1/2 dx sum e1^2` |
| `epw_dissipation` | total EPW energy handed to electrons per ps (Landau + collisional, the solver's own rates -- with `terms.epw.solver: combined` the Landau rate plus either the default Raman absorption `nu_R (n/n_env + dn)^2` on the EPW energy density or the longitudinal EPW collision rate selected by `combined_collisions: longitudinal`; the electric-energy loss times the total-to-electric factor `2 n_env/n`, the warm-fluid $\omega\,\partial\epsilon/\partial\omega$ of an EPW at its carrier $\omega_{p0}$, which the separate solver's SRS couplings conserve exactly (the TPD and combined couplings carry no density factor, so with them it matches the laser energy lost only at `n = n_env`; before 2026-11-17 the factor was the first-order `2 (2 - n/n_env)`, 16 % lower at `n = 0.6 n_env`); the state's `gamma_L` when HPE or `terms.qle.landau_evolution` evolves it; signed with `terms.hpe.allow_growth` and with the QLE rate, negative = net transfer from the electrons to the EPW) | absorbed fraction / hot-electron source |
| `epw_boundary_loss` | total EPW energy removed by the absorbing boundaries per ps (the same `2 n_env/n` factor) | — |
| `incident_flux`, `transmitted_flux` | pump flux at probes near each edge | `incident_t`, `T_t` |
| `incident_pump_flux` | incident laser power: the pump's one-way flux into the box at its entrance probe(s) (evolved pump; it carries the injector's launch deficit and none of the pump light leaving the box) or the prescribed pump's own x-flux (beam angles and fractions, envelope, pulse shape); also with a prescribed pump and no SRS | `incident_measured` |
| `reflected_flux`, `backrefl_flux` | Raman flux leaving left / right | `R_t` |
| `reflectivity`, `e1_sq` | legacy probes (unchanged) | — |

`post_process` logs scalar metrics with the same names as `osiris_lpi` (`laser_reflectivity`, `laser_transmissivity`, `laser_absorbed_frac`, per-quarter `_seg{i}of4` variants, `epw_growth_rate` per $\omega_0$ with the identical automated fit window, `electron_energy_frac_final`, and `laser_incident_flux_ratio`). Every laser fraction is a fraction of the incident power the run delivered, the window mean of `incident_pump_flux` (`electron_energy_frac_final`: of its time integral; `laser_incident_flux_ratio` is its mean over the run past the first 5 %); `osiris_lpi` divides by the nominal $I_0 = (a_0\omega_0)^2/2$, so the two agree when the launched flux is the nominal one (its `laser_incident_measured_frac` = 1). With the pump evolved, `laser_reflectivity` = 1 − (net flux in at the entrance)/incident counts all light leaving through the entrance, the Raman light and the pump light (SBS, a turning point): $R_{SRS} + R_{E0}$; `laser_reflectivity_naive` is the Raman light alone. With a prescribed pump `laser_reflectivity` is the Raman flux over the pump's x-flux. A window whose mean incident power is below $10^{-3}$ of the largest window's (the laser off) logs no fractions. Before 2026-11-17 the evolved budget was divided by the second-half mean of the net incident flux, which gave $R_{SRS}/(1 - R_{E0})$, the prescribed reflectivity by 1 (a factor cos θ too low, 0.866 at 30°), `laser_incident_flux_ratio` was the mean net incident flux, and `laser_absorbed_frac_epw` / `electron_energy_frac_final` by the nominal $I_0$ (over the whole run for the latter). The laser budget is oriented on the pump's entrance face: x-min, or x-max when every beam is leftward; with beams entering from both faces R, T and absorbed are not logged, `laser_net_flux_left` / `laser_net_flux_right` (signed +x net fluxes in units of the nominal incident flux) and `laser_absorbed_frac_epw` (over both faces' incident power) are.

### Electron Plasma Waves

$$
\nabla \cdot \left[ i \left(\frac{\partial}{\partial t} + \nu_e^{\circ} \right) + \frac{3 v_{te}^2}{2 \omega_{p0}} \nabla^2 + \frac{\omega_{p0}}{2}\left(1-\frac{n_b(x)}{n_0}\right) \right] \textbf{E}_h = S_{TPD} + S_h
$$

### Two Plasmon Decay

$$
S_{\text{TPD}} \equiv \frac{e}{8 \omega_{p0} m_e} \frac{n_b(x)}{n_0} \nabla \cdot [\nabla (\textbf{E}_0 \cdot \textbf{E}_h^*) - \textbf{E}_0 \nabla\cdot \textbf{E}_h^*] e^{-i (\omega_0 - 2 \omega_{p0})t}
$$

### Laser Driver

We only have a plane wave implementation for now:

$$
E_0(t, x, y) = \sum_j^{N_c} A_j ~ \exp(-i k_0 x - i \omega_0 \Delta\omega_j ~ t + \phi_j)
$$

## Boundary Conditions

Set per axis under `terms.epw.boundary`:

| Value | Behaviour |
|---|---|
| `absorbing` | A damping layer of width `grid.boundary_width` is applied at both ends of that axis. By default (`grid.boundary_profile: exp`) it is LPSE's exponential layer (see the configuration reference); with `boundary_profile: tanh` the mask is $\exp(-\alpha \, dt \, (1 - \text{env}_x \text{env}_y))$ with $\alpha =$ `grid.boundary_abs_coeff` and a tanh ramp over `boundary_width / 5`, so the envelope is attenuated smoothly rather than clipped. |
| anything else | **Periodic** — the underlying representation is spectral, so this is the default behaviour when no absorbing layer is requested. |

`x` and `y` are configured independently, which is the usual arrangement for TPD: absorbing along the
density gradient, periodic transverse to it. The $k=0$ mode is masked out of the spectral operators.

## Forcing and Drivers

With `terms.light.pump_depletion: false`, the laser is prescribed forcing and is therefore appropriate
only while depletion is negligible. With depletion enabled, the injected pump propagates through the
box and receives the reciprocal TPD and/or SRS feedback described above.

| Term | Role |
|---|---|
| $E_0$ (laser driver) | A sum of $N_c$ plane-wave components, each with amplitude $A_j$, frequency offset $\Delta\omega_j$, and phase $\phi_j$. Bandwidth models (SSD, CPP speckle) are built by populating these components — see the example decks `tpd-static-cpp-speckle.yaml` and `tpd-dynamic-ssd-speckle.yaml`. |
| $S_\text{TPD}$ | The two-plasmon-decay source coupling $E_0$ to the plasma-wave envelope. |
| $S_h$ | A noise/seed source for the plasma waves. |
| $\nu_e^\circ$ | Landau damping of the plasma-wave envelope. |

### Ion-acoustic waves

Enable `terms.iaw.active` to evolve the local fractional density perturbation
$\eta=\delta n/n_b$ and the ion velocity divergence $w=\nabla\cdot\mathbf u_i$.
For the spectral combined solver with stationary background, no ion noise
or collisions and temperatures in energy units,

$$
\begin{aligned}
\partial_t\eta &= -w, \\
\partial_t w &= -\nabla^2(c_s^2\eta+U)-2\widehat\gamma_i w, \\
c_s^2 &= (ZT_e+3T_i)/(A m_p), \\
U &= \frac{Ze^2}{4m_e A m_p}\left(
\frac{|E_0|^2}{\omega_0^2}+\frac{|E_1|^2}{\omega_{p0}^2}\right).
\end{aligned}
$$

Here $\widehat\gamma_i$ is the Fourier multiplier for ion Landau **amplitude**
damping. The acoustic propagator integrates the homogeneous damped oscillator
exactly in each mode. The subsequent kick adds $\Delta t_i k^2\widehat U$
to $\widehat w$. Starting from rest, a drive maximum first produces outward
flow and then a density depression. The combined envelope $E_1$ contains
both Raman light and the EPW at the same carrier. Its squared magnitude
retains their local interference. A separate EPW drive would count that
energy twice.

#### Prescribed-pump HFHI

The general module and prescribed-pump scans share the ion step.
The pump drives the ions and stays prescribed. For local feedback the
combined field sees $n_b(1+\eta)$ before each SRS and TPD source update.
For a light substep of length $h$ the extra phase relative to the fixed
background is

$$
\exp\left[-i\frac{\omega_{p0}h}{2}\frac{n_b}{n_{\rm env}}\eta_{\rm mid}\right].
$$

The timeline interpolates between the old and new ion densities at the
light substep midpoint, including when one ion step spans multiple field
steps. Disabling `terms.light.interpolate_sources` selects the new density.
Raman absorption, when enabled, uses the same perturbed density.

```text
pump(t), E1(t), ion state
        │
        ├──► SplitStep.iaw_first ──► IonAcousticWave ──► updated ion state
        │                                    │
        │                            density timeline
        ▼                                    ▼
CombinedSolver ──► local phase and absorption ──► SRS + TPD source
    ▲                                                 │
    │                               longitudinal / transverse propagation
    │                                                 │
    └──── next light substep ◄──── noise and absorber ─┘
```

For an external waveform, start from a prepared spectral combined config
(after grid and background setup). Supply complex fields in component-first
XY layout `(2, nx, ny)` for an in-plane pump or component-last XYZ layout
`(nx, ny, 3)` with `xy=False`. The returned dictionary carries `E1` and
the enabled ion fields between steps. This API accepts unpacked fields.

```python
from adept._lpse2d_cpp.core.vector_field import SplitStep

step = SplitStep(cfg)
state = step.initial_prescribed_state(field_xy)
state = step.advance_prescribed(0.0, state, pump_xy, xy=True)
```

Here `pump_xy(t)` returns the pump at time $t$ in ps. An optional
`noise_stop_ps` disables longitudinal noise at and after that time. Use
`checkpoint_substeps=True` to rematerialize individual XY substeps during
differentiation. XY requires unmasked combined sources and an unfiltered
pump. Use the full module for pump depletion, seed injection, hybrid
particles or quasilinear evolution.

### Hybrid particles and the 2D boundary

The HPE particle tracker supplies self-consistent Landau-damping feedback and hot-electron diagnostics in both quasi-1D and 2D runs. For `ny > 1`, a single box-wide ensemble carries `(x, y, p_x, p_y)` and samples both electric-field components; angle-resolved projected-velocity histograms provide the resonant distribution for every `(k_x, k_y)` mode without assigning particles to individual grid cells. Periodic boundaries wrap particles, while reservoir walls use flux-weighted thermal-tail reinjection. HPE can be combined with TPD, SRS, pump depletion, and IAWs, as demonstrated by `configs/lpse-2d/tpd-srs-iaw.yaml`; `srs-hpe.yaml` remains the smaller quasi-1D example.

## What Gets Saved

**`binary/`**:

| File | Contents |
|---|---|
| `fields.xr` | The real-space envelope fields over time |
| `k-fields.xr` | The same in wavenumber space — this is where TPD growth is measured |
| `series.xr` | Scalar time series |

When IAWs are active, `fields.xr` and `k-fields.xr` also contain `iaw_density` and `iaw_velocity_divergence`; `series.xr` includes `iaw_density_sq` and `iaw_density_abs_max`.

The plasma-wave entries are built from the solver state, the k-space potential `phi_k` (numpy FFT convention). In a full-grid save (no `save.fields.x` / `y`), `k-fields.xr` holds `phi = phi_k`, `ex = -1j * kx * phi_k` and `ey = -1j * ky * phi_k` (fftshifted), and `fields.xr` holds their `ifft2`, so its `ex`, `ey` are $-\partial_x \phi$, $-\partial_y \phi$ of its `phi`, the same field the solver evolves and that the `series.xr` quantities `e_sq` and `epw_energy` integrate. An interpolated save does not satisfy these identities: its `fields.xr` `phi`, `ex`, `ey` are the full-grid fields interpolated to the save points, and its `k-fields.xr` is their DFT on the save grid scaled by `(nx * ny) / (nx_save * ny_save)`, so neither the `ifft2` of its `k-fields.xr` nor a derivative of its coarse `phi` reproduces its `fields.xr` (see [`save.fields`](config.md#fields)). Field saves written before this was fixed (October 2026) carry an extra factor `4 / (nx * ny)` on `fields.xr` `ex` and `ey` only.

Every save is taken at a solver step time `n * grid.dt`: `series.xr` at every step, the field saves every `max(round(save.fields.t.dt / grid.dt), 1)` steps. Before October 2026 the series axis was `linspace(0, tmax, nt)` (spacing `nt * dt / (nt - 1)`) and the field-save axis `linspace(tmin, tmax, ...)`, so most samples fell between two steps, where the solver's dense output is the linear interpolation `(1 - s) y_n + s y_{n+1}` of the state. For an envelope mode rotating by $\theta$ per step that scales its $|\phi|^2$ by $1 - 2 s (1 - s)(1 - \cos\theta)$; on the old series axis the fractional step `s` of sample `k` was `k / (nt - 1)`, from 0 at the start to its worst, 1/2, at mid-run. In the `test_linear_closure` box (dt 6 fs, tmax 0.45 ps) the Landau decay rate fitted from the old `e_sq` was 0.90 of the applied analytic rate (0.997 on the step axis), and a freely rotating single mode ($\theta$ = 1.89 rad per step), whose `e_sq` is constant, read 0.34 of its value at mid-run.

**`plots/`**, per field `k`:

| File | Contents |
|---|---|
| `<k>_x.png`, `<k>_x_r.png` | Spatial profiles, magnitude and real part |
| `<k>.png`, `log-<k>.png`, `real-<k>.png` | Slices, linear / log / real part |
| `spacetime-<k>.png`, `spacetime-log-<k>.png`, `spacetime-real-<k>.png` | Space-time plots |

The log-scaled space-time plots are the ones to read for instability growth rates.

### Reproducibility

Runs are reproducible to round-off, not bit for bit. XLA compiles mathematically identical configurations
(for example a scalar `B_z` and the vector `[0, 0, B_z]`, or two- and three-component fields with `E_z = 0`)
into different programs whose floating-point operations may be fused or ordered differently, and on GPU
the scatter-adds (particle histograms and deposits) use atomics whose summation order changes from run to
run. The differences start at one unit in the last place (observed: one element of the HPE push off by
2e-16 relative in 1 of 5 GPU runs) and grow to about 1e-13 relative over a run (macOS CPU). The tests
compare such cases with `rtol 1e-12`; a fixed seed gives the same noise and particles, not the same bits.

## Configuration Reference

See the [Configuration Reference](config.md) for complete YAML schema documentation.

## Departures from LPSE

The LPSE-parity solver paths follow the original LPSE C++ code (`original-lpse/src`) unless noted.
This section collects the differences known from an audit on 2026-10-21 (the configuration
reference, code comments, commit messages and the LPSE sources). It may still be incomplete; add
any new departure here. LPSE source lines marked "unverified" were not checked against the C++.

### Intentional departures

| Area | LPSE | adept | Decided by / commit |
|------|------|-------|---------------------|
| HPE rate limits with `terms.hpe.energy_conservation` | clips the HPE rate (`ElectronTracker.cu:2792`) before the energy-conservation multiplier, applied with no second clip (`LwSolver.cpp:823`, `LightSolver.cpp:3707`) | clips the resonant modes again after the multiplier; the energy balance then holds only where the limits do not bind | user decision (PR #372 review), 971f999 |
| FD IAW fine-to-coarse transfer (`terms.iaw.solver: fd`, `super_samples > 1`) | point-samples the fine grid (`SuperSampleGrid_1f1::copyFineToCoarse`), never masks the density (`isAntiAliasNelf = false`, `IawSolver.cpp:887`) | FFT truncation to the EPW grid, multiplied by the coarse IAW band (k = 0 kept) | user decision (PR #378 review), 1d2bac5 |
| FD combined Landau step (`terms.epw.solver: combined`, `terms.light.solver: fd`) | linear coefficient `gamma dt` whenever `gamma dt < 1e-3`, i.e. for every negative rate (`LwSolver.cpp:825`) | linear only for `abs(gamma dt) < 1e-3`, `-expm1(-gamma dt)` otherwise; differs only for negative rates (QLE `landau_evolution`, HPE `allow_growth`) | PR #378 / #387 review, 85f29cc |
| IAW noise support (every IAW solver) | the disc `abs(k) < (1 - antiAliasing.range) pi / h_coarse` with `abs(k) < iaw.maxWavenumber`, `k != 0` (`IawSolver.cpp:2580`), `div v` zeroed outside it while the noise is on (`:2606`), for the spectral and fd paths alike | the same disc intersected with the retained band, `div v` zeroed outside it as LPSE (the spectral and explicit solvers kicked the whole retained rectangle before 2026-11-17, `4/pi` = 1.27x the modes with `dx = dy`); differs only where the disc reaches past the anti-aliasing mask (e.g. `grid.dealias: rectangular` with `dy > dx`) | PR #378 review, 85f29cc; review 2026-11-16 B12 |
| `terms.epw.source_window` with the combined solver | the combined path applies no `restrictRange` (`LightSolver::calculateSources`, `LwSolver::make_E0E1`) | the window multiplies the combined unified source, with either light solver | adept extension; fd path adec784 |
| `terms.epw.source.srs_k_filter` with the combined solver | `LwSolver::make_E0E1` filters only the `E0 . E1*` product, `E0` and `E1` each at its own cutoff | filters `E0` in both terms of the unified source, `E1` unfiltered | pre-existing; recorded in adec784 |
| Prescribed (undepleted) pump timing | the static pump is computed after the LW step at the step's start time (`ZakharovSolver::evolve` -> `LightSolver::computeFields`), so the IAW and LW read the previous step's pump, and none on the first step | the pump at the step's start `t` is written before the IAW and EPW (or combined-field) consumers | PR #387 review, 5119513 |
| Quasi-1D resonance-absorption k filter (`ny = 1`) | the zero-width transition makes the filter all-zero and erases the pump every damping update | a sharp passband `abs(k) <= filter_width K_nyq` | PR #378 review, 8b1430b |
| Resonance absorption with `landau_update > 1` | the increment is computed every `LdUpdate` sub-steps and re-applied on each sub-step in between, rate capped at `1/dt` (`LightSolver.cpp:4670-4674`, `:4820-4831`, `:4682`) | applied on the due sub-steps over the whole interval `T`, rate capped at `1/T`; identical at `landau_update: 1` (LPSE's default) | ae0bfe6 |
| QLE diffusion tensor | the continuum form sampled at the velocity nodes, with the cold `1/v` Jacobian (`QuasilinearEvolution.cpp:1000-1050`): modes between the node samples are damped without heating the VDF once the k spacing is finer than a velocity cell's k-space footprint | every mode's resonance `delta(w_k - k . v)` deposited as a cell average (linear weights in 1-D, a bilinear line deposit in 2-D); the Bohm-Gross Jacobian is exact | review 2026-11-16 A9 |
| QLE Landau rate (`landau_evolution`) | the raw non-relativistic slope functional of `f`, 0 where the phase velocity is off the grid, not thresholded | the slope functional calibrated per mode to the configured fluid rate (form, threshold, multiplier), and each mode's diffusion scaled by the same coupling so the exchange balances; off-grid modes keep the fluid rate; refused without `terms.epw.damping.landau` | review 2026-11-16 A9 |
| QLE Fokker-Planck update | explicit `C d2f + D df` with `D = d_i C_ij` (`QuasilinearEvolution.cpp:332-341`; `qle.includeDerivativeInDiffusionTensor`) | conservative flux form `d_i (C_ij d_j f)` with zero-flux walls; `derivative_in_tensor` accepted and ignored | 078ec22 |
| QLE Landau-rate gradient | spectral derivative of `f` with the default `qle.solver = spectral` (`QuasilinearEvolution.cpp:1132-1138`) | `f d(ln f)` by central differences, the plain difference where a neighbour sits at the floor | 078ec22, 621b27b |
| QLE sub-cycling and `qle.solver = implicit` | explicit sub-cycles without a cap (`QuasilinearEvolution.cpp:264-277`); `implicit` is an ADI theta scheme, theta 0.5 in 2-D, 0.67 in 3-D (`ParameterManager.cpp:1063-1067`) | beyond `max_subcycles` a backward-Euler (theta = 1) step solved by CG in 1-D or BiCGSTAB in 2-D; the translator maps `implicit` to it, `qle.theta` is not translated | 0a9a3d0 |
| FD IAW PPM upwinding | both face fluxes of a cell chosen by the cell's own flow sign (`IawSolver.cpp:1179-1195`) | one flux per face, upwinded by the face velocity; identical for single-signed flow, conservative where it reverses | 962e2a1 |
| Non-local thermal filamentation | modes outside the IAW band are left unmultiplied by `abs(k)^(4/3)` (`ZakharovSolver.cpp:2546-2559`) | those modes are dropped | b4828ad |
| Thermal-filamentation normalisation | `coeff3 = 2 dimensionsCoeff2 totalDensity / conductivity` (`ZakharovSolver.cpp:2567-2600`) | adept's own normalisation of the same source form (agreement unverified) | a498561 |
| Spectral light injectors | tanh sigmoid of width `laser.spectral.injectorWidth`, default `lambda_vac / 2` (`SchrodingerSolver3.cpp:5567-5590`, `LightSolver.cpp:1033-1039`) | Gaussian source of default width `pi / k(n_inject)`; `injectorWidth` is not translated | 32f8c44 |
| `terms.light.snap_beam_ky` (default `true`) | snaps the direction of every beam without a transverse profile (`beamWidth == 0 \|\| sgOrder == 0`) to the periodic y grid, never a profiled beam (`SchrodingerSolver3.cpp:2369`, `:2745`, `:4104`; `adjustForPeriodicInjector`, `:4451-4471`) | the same rule by default; `false` (adept only) leaves the uniform beams unsnapped too; the translator does not override it. Until review 2026-11-16 B9 adept snapped profiled beams as well (up to half a y mode: -0.29 / +0.63 deg for 20 / -35 deg beams on a 12.8 um box) | b3b89cb; review 2026-11-16 B9 |
| Pump and Raman light time steps | a separate `numStepsPerStep` per light class (`Lpse.cpp:1217-1238`) | both at the finer step | 6a73f94 |
| Beams entering from the x-max face | (unverified) | the injector plane sits one cell off LPSE's (translator note) | 6eda074 |
| HPE tracker | a boxcar VDF over `stepsPerLandauUpdate` steps, filtered and integrated over the resonant plane with no calibration, `blend.gamma`, the whole Maxwellian loaded (`ElectronTracker.cu`) | an exponential-moving-average histogram (`tau_damping`) every EPW step, 1-D or `n_angles` projections, per-k calibration to the analytic rate, the analytic rate below `v_min + v_blend_buffer`, tail-only loading | fcf7295, 9b78d9b |
| EPW time level the light reads (`terms.light.interpolate_sources`) | the Raman source and the SRS pump depletion read `rho` formed inside the LW step after the linear step and the noise, before the density detuning, absorber and sources (`ZakharovSolver.cpp:1627-1689`), interpolated between the previous and the current step's `rho` (`LwSolver::updateLwOld`, `LightSolver.cpp:4245`, `:4273`) | interpolates between the potential before and after the whole EPW step (`core/vector_field.py`). LPSE's `rho` lacks the step's detuning phase `wp0/2 (n/n_env - 1) dt` and its source increment. In a scalar two-mode model of the two orderings (resonant SRS pair at 0.15 n_c, `n_env` 0.25, `k lambda_D` 0.3, 351 nm, coupling 5/ps, 20 light sub-steps; detuning phase 0.54 rad per fs) the growth rate over the exact one is 0.995 (adept) against 0.974 (LPSE's order) at `dt` = 0.5 fs, 0.981 against 0.902 at 1 fs and 0.929 against 0.640 at 2 fs | physics review 2026-11-16 B4 (kept; no code change) |
| HPE magnetic field (`terms.hpe.magnetic_field`, LPSE `hpe.magneticField`) | kicks the momentum by `+dt (e/m_e) v x B` (`ElectronTracker.cu:1731-1739`, CPU copy `:4274-4280`), the sign of a positive charge, while its electric push uses `q/m = -e/m_e` (`:3362`): its electrons gyrate the wrong way. The kick is explicit, so `abs(u)` grows by up to `sqrt(1 + (omega_c dt / gamma)^2)` per particle step | the electron's force `-(e/m_e) v x B`, as an exact rotation by `abs(omega_c) dt / gamma` per push sub-step (`core/hpe.py`): the opposite gyration sense for the same B (the Larmor turn of the wall fluxes and the sign of `p_z` from an in-plane B are reversed). The deck translator passes `hpe.magneticField` unchanged and notes this; negate the vector to reproduce an LPSE run | physics review 2026-11-16 B21 (kept) |
| Absolute-threshold noise level (`find_threshold_lpse`, `gain_criterion`) | `checkIsAboveThreshold` keeps the running mean `A_noise` and its count in function-`static` variables (`AbsoluteThreshold.cpp:84-85`, `:117-124`), never reset, so every run of the search adds its samples in `noiseTimeRange` to one mean over all runs so far | each run's own mean over its own samples: a run's verdict depends on that run alone, not on the runs before it. The two agree when the statistic before `noiseTimeRange[1]` is the same in every run (both codes reseed the noise identically per run) and differ by how much the pump already changes `max abs(rho)` there; not quantified | review 2026-11-16 B17 (adept kept) |
| FD IAW drive on the fine grid (`terms.iaw.solver: fd`, `super_samples > 1`) | `iaw.interpType`: linear interpolation (`SuperSampleGrid_1f1::copyCoarseToFine_linear`) by default when `laser.solver = fd`, spectral otherwise (`IawSolver.cpp:285-294`, `ZakharovSolver.cpp:1891`) | always spectral (FFT zero-padding, `iaw_fd.upsample`), exact for the band-limited drive; the translator notes LPSE's linear default and reports an explicit `interpType = linear` | linear interpolation multiplies the in-band drive by `cos^2(k dx / 4)` per axis at `super_samples` 2 (0.905 at `k = 2 k0_vac`, `dx = lambda_0/10`; 0.976 at `lambda_0/20`) and moves `sin^2(k dx / 4)` of it to an image `2 pi / dx` away; affects test_003/004/014/015/018/021 | review 2026-11-16 B5 |
| FD IAW noise with `landau_form: full` | the kick `A N sqrt(exp(2 dt (nu_io abs(k) + nu)) - 1)` always uses the simplified rate (`IawSolver.cpp:2585`) while the k-space step damps at the full Krall-Trivelpiece rate (`:2477-2496`) | the kick uses the applied rate `gamma_full + nu`, so the fluctuation-dissipation balance holds for the damping it acts against | per-mode stationary amplitude adept/LPSE `sqrt((gamma_full + nu)/(nu_io cs abs(k) + nu))`: 1.8 at `nu_io` 0.1, `nu` 0 for H (Te 2, Ti 1 keV, `gamma_full / (cs k)` = 0.33), 1.35-1.42 for CH (Te 4, Ti 2 keV); with `nu_io = nu = 0` LPSE refuses the deck (`:2557`), as does the translator | review 2026-11-16 B13 |
| FD IAW mean of `div v` (`terms.iaw.solver: fd` with thermal filamentation, no noise) | the fd k-space step keeps the `k = 0` mode of `W`, damped at `2 nu` (`IawSolver.cpp:2467-2513`), and `forceAverageToZero` is off with thermal filamentation (`:196-199`), so a non-zero box mean of the masked heating source accumulates in `<W>` and drifts `<Nelf>`; the noise, when on, zeroes it (`:2582`, `:2606`), and the spectral path always does (`ZakharovSolver.cpp:2080`) | zeroes it in every solver, as LPSE's spectral path: a uniform heating raises the mean temperature and drives no pressure gradient, so the source's mean is an artefact of the masks and the density weighting | none for a uniform density without source window, injector or absorber masks (the heating `X_w` has zero mean); otherwise LPSE's uniform density drift from the mean of `K (n/n_c)^2 X_w` times the masks (not quantified) | review 2026-11-16 B14 |
| Raman seed `raman.N.wavelengthShift` (translator) | `frequencyShift = -1e-4 dlambda / lambda_0` with the pump's wavelength, since `lightWavelength_um` is set to the Raman one only after the beams are read (`LightSolver.cpp:942`, `:1730`, `:2420`), times the Raman carrier `W1` (`:2425`) | `delta_omega = -dlambda / lambda_1` with the Raman light's own vacuum wavelength `lambda_1 = lambda_0 w0 / W1` (`W1 = w0 - wp0`; `wp0` combined), the key's meaning | LPSE's shift is `w0 / W1` times adept's: 2x at 0.25 n_c (separate and combined), 1.46x at 0.1 n_c (separate); no shipped deck sets the key | review 2026-11-16 B19 |
| Resonance absorption along a periodic y axis (2-D, light `Labc.y + Loff.y = 0`) | applies its beaches along every axis (`beachRA.fullBeachX`, `beachSource.halfBeachX`, `LightSolver.cpp:2534-2543`); along an axis without a layer `1 - sCurve` of zero width is 0 (`Beach.h:146-168`), so the RA Landau increment is zero everywhere -- only the warm term and the radial filter act -- and the warm term is zero on the first and last y node | leaves a periodic axis unmasked: Landau damping of the longitudinal part and the warm term on every row; the translator notes the difference. The absorbed fraction differs (not measured) | review 2026-11-16 B10 |
| Resonance absorption at `terms.light.fd_order` 4 / 6 | refused (`LightSolver.cpp:925`); `gradDivEo` is the second-order 9-point stencil (`:5163-5246`) | the warm term with the light solver's own stencils of that order: at order 2 LPSE's stencil (rtol 1e-12), at 4 / 6 converging at the stencil's order (relative error on a longitudinal plane wave at `abs(k) dx = 0.34`: 1.1e-2 / 1.2e-4 / 1.7e-6 at order 2 / 4 / 6; `test_resonance_warm_term_converges_at_the_stencil_order`). LPSE decks never reach it | review 2026-11-16 B11 |
| Injected wavenumber of a frequency-shifted beam or colour (`beams[].delta_omega`, colours, `drivers.E1.delta_omega`) | `Ko_ijk = (Wo/C) sqrt(1 - n/(1 + dw)^2)` (`SchrodingerSolver3.cpp:2363-2366`, density in units of the carrier's critical density), the beam's wavenumber divided by `1 + dw`, so an unsnapped oblique beam also enters at `sin(theta)/(1 + dw)`; amplitude `(1 - n/(1 + dw)^2)^(-1/4)` (`:2413`) | the exact `(w0/c) sqrt((1 + dw)^2 - n)`, within `dw^2/(2(1 - n))` of the envelope equation's own mode `(w0/c) sqrt(1 + 2 dw - n)`, at the beam's angle; the same amplitude factor (since review 2026-11-16 B15; it was `(1 - n)^(-1/4)` for every colour, `abs(E)^2` too large by `n dw/(1 - n)`). Continuum TF/SF injector, n = 0.1, dw = 0.01 (0.03): LPSE launches `abs(E)^2` 0.990 (0.972) of the physical WKB value with a backward wave of 0.5 % (1.4 %) amplitude, adept 1.00005 (1.0005) with 2e-5 (2e-4). The launched flux of the envelope model, `(c^2/w0) Im(E* dE/dx)`, is `I` to 1e-5 in LPSE (its two first-order errors cancel) and `I (1 + dw)` in adept (the model's group velocity `c^2 k/w0` instead of `c^2 k/w` at the physical amplitude) | review 2026-11-16 B15 |

### Differences found by the 2026-10-21 audit, not yet decided

These are not documented as intended and may be unintended.

- **KAP phase groups on the evolved pump.** LPSE groups an evolved pump's beams by side, frequency
  shift and offset unless `laser.N.group` is set, and a group jumps together (`LightSolver.cpp:1536-1557`,
  `sortBeamsDynamic`; `updateInjectorPhases`); only its static pump makes each beam its own group.
  adept makes every beam independent on every pump path (46833f9). Multi-beam KAP decks with an
  evolved pump differ.
- **IAW amplitude clamp.** LPSE applies `iaw.amplitudeClamp` (default 0.9) only on the fd path
  (`IawSolver.cpp:932`; the spectral call is commented out, `ZakharovSolver.cpp:2057`). The translator
  writes `max_density_perturbation: 0.9` for every IAW solver, and adept also clips after the spectral
  and explicit steps. It acts only at `abs(dn/n) > 0.9`.
- **Landau lower threshold with HPE.** LPSE applies `lw.landauDamping.lowerThreshold` to
  `LDgammaE * LD_multiplier` in the EPW step (`ZakharovSolver.cpp:2880-2883`); adept applies it to the
  static analytic rate and to the QLE's evolved rate, not to the HPE rate. Only with
  `landau_lower_threshold > 0`.
- **`hpe.dampingRateMinFraction`** (LPSE floors evolved rates at a fraction of the static rate;
  default 0, off; `LwSolver.cpp:2366-2379`) is not ported and the translator does not report it.
- **HPE energy-conservation gate.** LPSE re-solves the multiplier only while the averaged particle
  energy change is nonzero (`ZakharovSolver.cpp:2855`); adept has no such gate.

### Defaults that differ from LPSE

The deck translator writes LPSE's value except where noted, so these matter for hand-written configs.

| Option | adept default | LPSE default |
|--------|---------------|--------------|
| `grid.smooth_fft_size` | `true` | the deck's `grid.nodes` (the translator writes `false`) |
| `terms.light.suppress_sources_at_injectors` | `false` | `true` |
| `terms.iaw.boundary_width` | `grid.boundary_width` | `iaw.Labc` 0 |
| `terms.iaw.perturbs` / `drive` | all `true` | all `false` |
| `terms.epw.source.noise_debye_factor` | `true` | the Debye factor only with `isCalculated` |
| `terms.epw.source.noise_amplitude` | `1e-10` | 0 (1 with `isCalculated`) |
| `terms.hpe.v_min` | 2.5 vte (tail only) | the whole Maxwellian |
| `terms.hpe.feedback` | `true` | `false` |
| `terms.hpe.gamma_limit_damping` / `gamma_limit_growth` | 1500 /ps | 1e6 (ZAK units) |
| `terms.hpe.energy_conservation_steps` | 1 | 10 |
| `terms.hpe.nv` | 512 (also for translated decks without `hpe.velocityGrid`) | 300 |
| `terms.hpe.thermalization_probability` | follows the field boundaries | (1, 0, 0) (the translator writes (1, 0)) |
| `terms.light.transverse_source` | `true`: without the projection the longitudinal part of `E1` accumulates the SRS source and pairs with the EPW in a spurious instability (41/ps against LPSE's 5.8/ps in the test_006 cross-check) | `false` (its reference decks set `true`) |
| `terms.iaw.damping.landau` | none: required with `landau_form: simplified`, so that an IAW is never undamped by omission | 0 |
| `terms.iaw.noise_amplitude` | 1 /ps | 1 in ZAK rate units, `zakUnitsPerPicosecond` /ps (2.44 /ps at Te 2 keV, Ti 1 keV, Z 1, 0.25 n_c) |

### Defaults changed against the 11-02 port

Hand-written configs that leave these unset behave differently from the first `_lpse2d_cpp` release
(PR #372). Translated decks write every one of them.

| Option | 11-02 port | now | consequence |
|--------|-----------|-----|-------------|
| `terms.epw.source.noise_model` | `flat` | `thermal` | LPSE fluctuation-dissipation noise |
| `grid.boundary_profile` | `tanh` | `exp` | LPSE's exponential absorbing layer |
| `terms.epw.damping.landau_form` | `matlab` | `relativistic` | LPSE's `isRelativistic` default |
| `terms.epw.source.srs_k_filter` | `true` | `false` | the filter's zero-detuning cutoff removed the resonant mode below the envelope density |
| `drivers.E0.beam_sg_order` | 2 | 4 | the same `beam_width` is an order-4 super-Gaussian (1.22x the power at equal peak) |
| `drivers.E0/E1.turn_on_time` | 10 fs | 30 fs | LPSE `riseTime`; slower ramp |
| `terms.iaw.solver` | `explicit` | `spectral` | exact per-mode propagator, no CFL limit |
| `terms.iaw.damping.landau` | 0.1 | required (simplified form) | an unset rate is refused |
| `terms.iaw.damping.collisions` | 1e-5 /ps | 0 | collisionless; `collisions` is now the amplitude rate in every solver (the explicit step used to damp the amplitude at half of it) |
| `terms.hpe.omega_res` | `bohm_gross` | `lpse` | the HPE resonance is read at the envelope model's own dispersion `wp0 + 3 k^2 vte^2 / (2 wp0)` |
| step order | light before EPW | EPW before light | LPSE's order; not restorable |
| static pump swelling | local | constant | restorable with `drivers.E0.swelling: local` |

`terms.light.transverse_source` changed from `true` to `false` with the plan-2 work and is back to `true`.

### Metrics whose definition changed (physics review 2026-11-16)

These keep their names in the series and in MLflow but are computed differently from the 11-02 port and
from the stack before the review fixes. **Runs on either side of the change cannot be compared metric for
metric** (for example rerunning only some arms of a campaign): rerun every arm that is compared, or
recompute the older values from their saved fields.

| Metric | Before | Now | Size |
|--------|--------|-----|------|
| `epw_dissipation`, `epw_boundary_loss`, `electron_energy_frac_final`, `laser_absorbed_frac_epw` | EPW total-to-electric energy factor `2 (2 - n/n_env)` | `2 n_env / n`, the warm-fluid `w d(eps)/dw` at the carrier (review C3) | +8.5 % at `n/n_env` 0.72, +19 % at 0.6, 0 at `n_env` |
| `laser_reflectivity`, `laser_transmissivity`, `laser_absorbed_frac` and their windowed forms (evolved pump) | over the second-half mean of the measured net pump flux | window by window over `incident_pump_flux`, the one-way power entering the box (review C1, C4) | with pump light leaving backwards (SBS, turning point) `R_SRS / (1 - R_E0)` becomes `R_SRS + R_E0`; pulse shapes |
| `laser_reflectivity` (prescribed pump) | over 1 | over the pump's x-flux, `sum_b f_b cos(theta_b)` with the pulse shape (review C2) | 1 / cos(theta) for an oblique pump |
| `laser_absorbed_frac_epw`, `electron_energy_frac_final` | over the nominal `I0` for the whole run | over the measured incident power (review C4) | about 1/0.98 at 8 cells per wavelength (the injector's launch deficit), on top of the C3 factor |
| `laser_incident_flux_ratio` | net incident flux over nominal | delivered incident power over nominal | new meaning |
| `incident_pump_flux` | -- | new series | -- |
| `thomson_<i>_*` | sum of `phi_k` over a strict disc | window mean of LPSE's `rho_k = e k^2 phi_k / (m_e wp0^2)` over an inclusive disc (review B8) | different quantity and units |
| `hpe_ld_multiplier` (`energy_conservation`) | balanced twice the Langmuir energy | balances `abs(E_env)^2 / (8 pi)` once (review A6) | about 2x in the linear regime |
| QLE `gamma_L`, `vdf` (`landau_evolution`) | raw non-relativistic slope rate, node-sampled diffusion | calibrated rate, cell-deposited diffusion with the applied rate's coupling (review A9 and its bot round) | rate starts at the fluid rate; see `terms.qle` |
| `nu_coll` (`terms.epw.damping.collisions: true`) | Coulomb-log branch on Te in eV, no floor | LPSE's branch (Te in keV), `max(2, ln Lambda)`, `m_e c^2` corrected (review B22) | only Te < 10 Z^2 eV or `ln Lambda` < 2, else 2.7e-5 |
| `calc_threshold_intensity` | vacuum k0 | Simon et al. (1983) Eq. 39 with k0 at n_c/4 (review C7) | x1.155 |

### Translator restrictions

The deck translator reports decks it cannot represent exactly: one light solver, FD stencil order,
`interpolate_sources` flag and beam profile for both light classes; one `abc.lambda`, one `Labc` per
field and one anti-aliasing mask; one light absorber type (`abc.type`); PPM as the only FD-IAW advection scheme; no Raman resonance
absorption, per-beam KAP bandwidths, Raman pulse shape or `raman.sourceTerm.lw = false`; no y-face
beams or beams at 90 degrees; one Raman seed (`raman.1`, along -x from x-max, order-4 profile about `y = 0`, no phase or KAP bandwidth); LPSE's abbreviated beam format (`laser.intensity = [...]`) raises. LPSE's per-group flux normalisation of the pump beams (`laser.isNormalizeSources` for the evolved pump, always for the static one) is not ported; the translator reports decks with beams sharing a group (evolved) or a group's grid wavevector (static). Not translated and not reported: `laser.spectral.injectorWidth`,
`qle.theta`, `hpe.dampingRateMinFraction`.

### adept-only options

No LPSE behaviour to depart from: `grid.boundary_profile: tanh`, `boundary_abs_coeff`,
`dealias: isotropic | shifted-band`; `drivers.E0.envelope`, `speckle`, `drivers.E2`; EPW
`hyperviscosity`, `density_gradient`, `linear`, `landau_form: matlab`, `landau_multiplier`,
`noise_model: flat`, `tpd_form: matlab`; light `coupling: rotation`, `filter`, `transverse_fields`;
IAW `solver: explicit`, `feedback: envelope`; QLE `max_subcycles`; HPE `v_blend_buffer`,
`gather_refine`, `substep_courant`, `tau_damping`, `n_angles`, `omega_res: bohm_gross | wp0`.

The lpse2d branch with the MATLAB-prototype conventions (`lpse2d/lpse-parity`, PR #372) differs from
LPSE by design and is not covered by this section.
