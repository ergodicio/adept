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
