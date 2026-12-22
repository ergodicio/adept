# RES-187 wide-beam illustration

Run one case from the repository root with a configured Ergodic Tracker environment, one visible GPU and a fresh output directory. For example,

```bash
python -m experiments.res187.run wide results/wide
```

Each invocation uses the prescribed-pump CombinedSolver. The runner uses the Ergodic Tracker SDK through ADEPT’s hosted context. It saves NetCDF, scalar traces, maps, cuts, lineouts and six specialized PNGs under `plots/specialized/hfhi`. The legacy `mlflow` deck key supplies experiment and run names only. Keep the output directory if upload fails. The output directory contains a completion receipt after the upload check. Allow about 2.6 GB per wide field archive plus temporary setup files.

| Case | Domain in µm | Illumination |
| --- | --- | --- |
| long | 120 × 200 | Periodic phase plate |
| short | 80 × 200 | Same illumination and seed cropped at the low-density end |
| wide | 120 × 1000 | Periodic phase plate |
| plane | 120 × 1000 | Uniform plane wave with the same initial noise |
| absorb | 120 × 1000 | Same speckles and noise as wide, with a pump taper and transverse damping |

The input deck supplies 351 nm, 4 keV and a 600 µm scale length. The launch plane is x = −60 µm at 0.205 nc. The nominal mean incident x flux is 10¹⁴ W/cm². Each Fourier harmonic within the vacuum f/6.7 cone has equal flux and an independent fixed phase. WKB propagation includes field swelling. The absorbing control multiplies the propagated field by a raised cosine between |y| = 400 and 450 µm without rescaling the core. Cubic damping for the daughters acts in the remaining 50 µm on each side. The spectral grid remains periodic. This control changes both the light profile and the edge losses.

Run `python -m experiments.res187.report results` after collecting long, short, wide and plane under the same root. Include absorb for the edge comparison. The report uses FFmpeg for the wide movie and normalizes each frame by its own peak. Use the growth curves to compare amplitudes. The linear model omits depletion, damping in the interior and saturation.

## Reading binary/diagnostics.nc

- The solver measures the RMS daughter amplitude, participation width of the x-integrated intensity, fractional power near the rectangular cutoff and fractional power in the x absorbers as `rms`, `participation`, `cutoff_fraction` and `wall_fraction`. Times are in ps.
- `frames` holds 4 × 4 cell averages of projected intensities every 0.1 ps. The four channels are low-k transverse, low-k longitudinal, high-k longitudinal and high-k transverse. The split at 5 rad/µm precedes spatial averaging. The maps sum projected powers and omit interference terms between channels.
- `ky_power` gives the same channels on the original transverse Fourier grid every 0.05 ps. The light fraction uses low-k transverse power divided by total low-k power. The growth fit uses 12–16 ps.
- `flux` is pump x flux divided by the prescribed incident mean. The plotted peak amplitudes in each normalized map have separate scales.
