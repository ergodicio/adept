# Single-speckle HFHI in the combined LPSE envelope

Run `uv run run.py --cfg configs/lpse-2d/hfhi` from the ADEPT root.
For the second RES-245 reference, copy the YAML, set `hfhi.f_number` to 12
and give `mlflow.run` a distinct name. Use a double-precision JAX backend.
The `lpse-2d-hfhi` entry point is a specialized BaseLPSE2D module using
the three-component spectral CombinedSolver from #378 (49fa34b).
It preserves the spatially uniform component during propagation. Its
physical field still oscillates at the envelope carrier. The older
two-component port (2e48e10) filtered it out at every light substep.
The reference deck explicitly selects rectangular dealiasing.

## Physical convention

The vector envelope E1 uses the carrier ωp0 = ω0/2. Its longitudinal and
transverse projections represent the plasma and scattered light components.
The combined pump coupling includes TPD and SRS. This experiment imposes
a monochromatic Ey pump and a unit-amplitude Gaussian Ey seed, with no
pump depletion, noise, collisions or Landau damping. Absolute daughter
amplitudes depend on the seed and continued linear growth is unbounded.

In centered coordinates (µm), n/nc = n₀ + x/(4 Lₙ). The LPSE uniform
grid setup only sets box geometry. The actual ramp is saved in binary/fields.xr.
The intensity parameter is peak vacuum-equivalent I in W/cm² (I₁₄ = I/10¹⁴).
LPSE converts this to A = sqrt(8π I 10⁷ / c_cgs) / fieldScale.
We prescribe A exp(i 2π sqrt(1−n₀) x/λ₀) exp[−(x/a)²⁴ − y²/(2w²)],
with a = pump_half_length_um and w = f_number × λ₀. There is no additional
refractive-index amplitude factor. The cubic edge absorber acts on E1,
with separate x and y widths measured inward from the box edges.

## Reading a run

Read the `trace_*` metrics by solver step in MLflow or Ergodic Tracker.
These are logged during postprocessing. Use Artifacts for physical time axes.

- plots/history.png and binary/series.xr show the unnormalized Fourier norm in the
  primary disk, its inverse-transform amplitude at the center grid cell,
  transverse power fractions in both disks, RMS ky and adjacent-sample
  phase diagnostics. The first overlap and shift are undefined. The zero
  mode counts as transverse under the solver projector. That assignment
  is conventional because the direction of k is undefined at zero.
  `zero_mode_fraction` is its share of primary-band power.
  `em_fraction_nonzero` omits it from both sums after evolution.
- plots/localization.png shows the imposed intensity shape and final band-limited
  daughter powers. The daughters share one normalization. Final centroid
  and standard deviation metrics use these powers as weights.
- plots/spectrum.png and binary/k-fields.xr show the final longitudinal and
  transverse powers. The plot uses a common dB scale with both cutoff circles. Check for weight near a cutoff before interpreting a change.
- binary/fields.xr retains complex128 e1_x, e1_y and e1_z on t (ps), x (um)
  and y (um), static e0_y and background_density, and the final band-limited
  power maps. The carrier_rad_ps attribute gives the envelope frequency.
  Use the complex data for cross-run overlaps after matching grids, bands
  and observation times.

LPSE uses xarray with h5netcdf. Native complex fields require the HDF5
extension to NetCDF and may be unreadable by strict NetCDF clients.
The series and final spectral powers are real. To regenerate all plots
and summary metrics from a downloaded run directory, use

```python
from pathlib import Path
import xarray as xr
from adept._lpse2d_cpp.hfhi_diagnostics import plot_hfhi

with (
    xr.open_dataset("binary/fields.xr", engine="h5netcdf") as fields,
    xr.open_dataset("binary/k-fields.xr", engine="h5netcdf") as spectral,
    xr.open_dataset("binary/series.xr", engine="h5netcdf") as series,
):
    metrics = plot_hfhi(fields, spectral, series, Path("plots"))
```

Growth is the late-window slope of log amplitude. Compare center and band
growth and vary fit_start_ps. OLS standard errors describe fit scatter only.
The shift is −arg〈E(t),E(t+Δt)〉/Δt in the primary disk, wrapped at ±π/Δt.
Shorten diagnostic_steps to check aliasing. High temporal overlap alone
cannot establish mode continuity across f numbers. The reference saves
diagnostics every 10 fs and full fields every 250 fs. Field storage scales
as 48 × nx × ny × (1 + steps/field_steps) bytes in device memory before export.
Both cadences must divide the run, and field_steps must be a multiple of
diagnostic_steps. Recheck them when changing dt or duration.


## Reference checks

Run `python -m pytest tests/test_lpse2d_cpp/test_hfhi.py` for the driven
NumPy comparison, independent curl diagnostic and output round trip.
The prescribed Ey pump and seed stay in plane, so E1z should remain zero.
The independent step test also initializes a nonzero E1z.

For each f number, start from the reference YAML and change only the
setting in one row at a time. Keep the pump and seed fixed in physical
units when enlarging the domain.

| Check | Override |
| --- | --- |
| Transverse domain | `grid.ymin: -16um`, `grid.ymax: 16um` |
| Mesh | `grid.dx: 0.1um` |
| Light step | `grid.light_substeps: 4` |
| Absorption | `hfhi.absorber_rate_per_ps: 120` |
| Seed | `hfhi.seed_y_um: 1` |

Compare both EM definitions, growth at the center and in the band, and
late-window drift. A single refinement estimates sensitivity only.

## Reproduce RES-245 from Tracker

The [RES-245 experiment](https://tracker.ergodic.io/#experiment=99e7e6cc96aa9b400b370ee369dc64c6)
holds the 33 CPU simulations and the [analysis run](https://tracker.ergodic.io/?run=3d07301f31a02d8bdc1e92323a0aea2a)
with all four figures, six tables and the input IDs. Their original metric steps, timestamps, configs,
plots and xarray NetCDF files were imported from MLflow. Tracker creation times
reflect the import. See the source run ID and revision tags for provenance.
The first 12 controls used 6414c2f and the rest used 2b34db4 with the same solver.
The [run manifest](../benchmarks/hfhi/published.json) maps each case to a Tracker ID.

Use the repository environment with the [Tracker SDK and authentication](../README.md)
configured. From the repository root, these commands inspect the decks, reproduce
the archived results without solving, and repeat the analysis offline.

```sh
python -m benchmarks.hfhi list --only matched
python -m benchmarks.hfhi replay
python -m benchmarks.hfhi analyze
```

Replay downloads only config.yaml, binary/series.xr and binary/fields.xr to a
disposable cache under `workdir/hfhi` (allow 4 GB). For a single case use
`python -m benchmarks.hfhi fetch --only f85`. A second fetch reuses complete
cases with the same ID. Use a clean `--out` for a different scan.

To launch fresh CPU solves with JAX float64 and log to Tracker, start with one
case and resume the same scan with `all`. The second command runs the remaining
cases, fetches the outputs, analyzes them and publishes a separate analysis run.
Omit `--publish` to skip publishing the derived report. Each solve still uses
Tracker. Preserve runs.json to replay that scan with `replay --manifest`.

```sh
python -m benchmarks.hfhi run --only f85 --out workdir/fresh
python -m benchmarks.hfhi all --out workdir/fresh --publish
```

### Scan and analysis

* `controls` varies one parameter at f/5 and f/12. `boxes` compares 32 × 40,
  48 × 40 and 40 × 48 µm with 40 × 40 µm at each f-number. Interior overlaps
  use the common central 20 × 20 µm after filtering each full box.
* `matched` uses five (I₁₄, Lₙ in µm, Tₑ in keV, λ in nm) rows in
  [cases.py](../benchmarks/hfhi/cases.py). At ξ = 1 and 0.7 set
  f = 8ξ (I₁₄/3)^0.292 (Lₙ/600)^0.490 (Tₑ/4)^−0.835 (λ/351)^0.093.
  Compare each row with (3, 600, 4, 351) at that ξ without refitting.
* `modes` reuses four runs and adds f/3, f/8.5 and a +1 µm seed shift at
  f/8.5. The overlap is |u†v|/(‖u‖‖v‖) of the two complex in-plane components
  on a common Fourier grid. We allow an overall phase and retain relative
  phases. Repeat with the origin omitted and with |k| < 3 rad/µm.
* The curl diagnostic checks all 17 snapshots per case against the dense
  series. In runs.csv, em, nz, zero and k3 are percentages at 4 ps. Spread is
  the range of means over the final 0.5, 1 and 1.5 ps in percentage points.
  Center and band are log-amplitude slopes over 3–4 ps in inverse ps.
* modes.csv and overlaps.csv report the leading pattern. parity.csv splits
  the shifted seed under y reflection with (Ex,Ey) → (−Ex,Ey). dmd.csv and
  branch_overlaps.csv test dynamic mode decomposition ranks 2–5 over 1–4
  and 2–4 ps. The secondary curve uses rank 5 over 2–4 ps ordered by final
  amplitude. Its identification varies with fit settings. The 10 fs series
  selects the dominant frequency alias. Secondary frequencies from 250 fs
  fields remain ambiguous modulo 25.13 rad/ps.

### Findings

The largest outward change from 40 × 40 µm was 0.449 percentage points.
The eight matched comparisons averaged 0.700 points in absolute value.
The 3 keV case at ξ = 1 reached +1.981 points, close to the practical
2-point tolerance. The plotted ±3 points represent an empirical allowance
for a pair of runs, with no statistical confidence interpretation.

Between f/8 and f/8.5 the transverse fraction rises from 48.834% to 51.006%
with overlap 0.999282. Linear interpolation places equal power near f/8.27.
The data support a continuous dominant pattern at the sampled widths.
A narrow avoided crossing remains possible.

## Independent scale-length scan

Section 4 of RES-245 holds the reference optics fixed and varies the density
scale length and f-number independently. The following two commands start
the six initial endpoint solves. Each case goes directly to Tracker under
`Ln{length}-f{f}-box{size}`. Repeating a command reuses completed run IDs
in its output directory. Use a fresh output directory to rerun a case.

```sh
python -m benchmarks.hfhi.density 300
python -m benchmarks.hfhi.density 1200
```

Reuse xi1row1 and f85 from the published scan at 600 µm. Pass `--f` followed
by one or more f-numbers for bracket refinements and `--box 48` for domain
checks. Verify growth, localization, complex overlap and convergence of the
interpolated transverse wavenumber before proceeding to 450 and 900 µm.
