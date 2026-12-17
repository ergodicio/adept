# Single-speckle HFHI in the combined LPSE envelope

Run `uv run run.py --cfg configs/lpse-2d/hfhi` from the ADEPT root.
For the second RES-245 reference, copy the YAML, set `hfhi.f_number` to 12
and give `mlflow.run` a distinct name. Use a double-precision JAX backend.
The `lpse-2d-hfhi` entry point is a specialized BaseLPSE2D module using
the two-component spectral CombinedSolver on main (2e48e10). It removes the zero mode during propagation, unlike the earlier three-component reference at 02df382.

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

Open the MLflow run's Metrics tab for trace_ series indexed by solver step.
These are logged during postprocessing. Use Artifacts for physical time axes.

- plots/history.png and binary/series.xr show the unnormalized Fourier norm in the
  primary disk, its inverse-transform amplitude at the center grid cell,
  transverse power fractions in both disks, RMS ky and adjacent-sample
  phase diagnostics. The first overlap and shift are undefined. The zero
  mode counts as transverse under the solver projector.
- plots/localization.png shows the imposed intensity shape and final band-limited
  daughter powers. The daughters share one normalization. Final centroid
  and standard deviation metrics use these powers as weights.
- plots/spectrum.png and binary/k-fields.xr show the final two components on a common dB scale with both
  cutoff circles. Check for weight near a cutoff before interpreting a change.
- binary/fields.xr retains complex128 e1_x and e1_y on t (ps), x (um)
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
as 32 × nx × ny × (1 + steps/field_steps) bytes in device memory before export.
Both cadences must divide the run, and field_steps must be a multiple of
diagnostic_steps. Recheck them when changing dt or duration.
