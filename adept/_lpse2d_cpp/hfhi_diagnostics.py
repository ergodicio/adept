"""Human-readable and phase-preserving diagnostics for prescribed HFHI runs."""

from pathlib import Path

import jax
import numpy as np
import xarray as xr
from matplotlib.figure import Figure

from adept._run_tracking import log_metric_history

from .core.combined import longitudinal_transverse

T, X, Y = "t (ps)", "x (um)", "y (um)"
KX, KY = "kx (rad um^-1)", "ky (rad um^-1)"
COLUMNS = (
    "band_amplitude",
    "center_amplitude",
    "em_fraction",
    "comparison_fraction",
    "ky_rms_rad_um",
    "zero_mode_fraction",
    "em_fraction_nonzero",
    "overlap",
    "shift_rad_ps",
)


def growth(t, amplitude):
    """Log-amplitude slope and descriptive OLS standard error, in inverse ps."""
    if np.any(amplitude <= 0):
        raise ValueError("Growth fit requires nonzero amplitude")
    coefficients, covariance = np.polyfit(t, np.log(amplitude), 1, cov=True)
    return float(coefficients[0]), float(np.sqrt(covariance[0, 0]))


def report(cfg, pump, output, td):
    path = Path(td)
    h, g = cfg["hfhi"], cfg["grid"]
    fields, rows, overlap = (np.asarray(output[key]) for key in ("fields", "history", "overlap"))
    if not all(np.isfinite(a).all() for a in (fields, rows, overlap)):
        raise ValueError("Nonfinite HFHI fields or diagnostics; check resolution and signal power")
    dt = g["dt"] * cfg["save"]["diagnostic_steps"]
    t = np.arange(len(rows)) * dt
    # E ~ exp(-i delta_omega t); adjacent snapshots give a wrapped phase.
    shift = -np.angle(overlap) / dt
    history = np.column_stack((rows, np.r_[np.nan, abs(overlap)], np.r_[np.nan, shift]))
    attrs = {
        **h,
        "laser_intensity": cfg["units"]["laser intensity"],
        "carrier_rad_ps": float(cfg["units"]["derived"]["wp0"]),
    }
    series = xr.Dataset(
        {key: (T, values) for key, values in zip(COLUMNS, history.T, strict=True)}, coords={T: t}, attrs=attrs
    )
    x, y = np.asarray(g["x"]) - g["xmax"] / 2, np.asarray(g["y"])
    times = np.arange(len(fields)) * g["dt"] * cfg["save"]["field_steps"]
    space = xr.Dataset(
        {f"e1_{axis}": ((T, X, Y), fields[..., i]) for i, axis in enumerate("xyz")},
        coords={T: times, X: x, Y: y},
        attrs=attrs,
    )
    space["e0_y"] = ((X, Y), pump)
    space["background_density"] = ((X, Y), np.asarray(g["background_density"]), {"units": "n_c"})
    # Only the last frame needs derived maps. Earlier complex fields remain available for analysis.
    kx, ky = np.asarray(g["kx"]), np.asarray(g["ky"])
    mask = kx[:, None] ** 2 + ky[None, :] ** 2 < h["cutoff_rad_um"] ** 2
    parts = longitudinal_transverse(jax.numpy.asarray(fields[-1]), kx, ky, g["one_over_ksq"])
    spectral = xr.Dataset(
        coords={KX: np.fft.fftshift(kx), KY: np.fft.fftshift(ky)}, attrs={**attrs, "time_ps": float(times[-1])}
    )
    for name, part in zip(("longitudinal", "transverse"), parts, strict=True):
        part = np.asarray(part)
        filtered = np.fft.ifft2(part * mask[..., None], axes=(0, 1))
        space[f"final_{name}_power"] = ((X, Y), np.sum(abs(filtered) ** 2, axis=-1))
        spectral[name] = ((KX, KY), np.fft.fftshift(np.sum(abs(part) ** 2, axis=-1)))
    binary = path / "binary"
    binary.mkdir(exist_ok=True)
    for filename, ds in (("series", series), ("fields", space), ("k-fields", spectral)):
        ds.to_netcdf(binary / f"{filename}.xr", engine="h5netcdf", invalid_netcdf=ds is space)
    metrics = plot_hfhi(space, spectral, series, path / "plots")
    log_metric_history(
        (
            i * cfg["save"]["diagnostic_steps"],
            {"trace_" + k: float(v) for k, v in zip(COLUMNS, row, strict=True) if np.isfinite(v)}
            | {"time_ps": float(t[i])},
        )
        for i, row in enumerate(history)
    )
    return {"x": space, "k": spectral, "series": series, "metrics": metrics}


def plot_hfhi(space: xr.Dataset, spectral: xr.Dataset, series: xr.Dataset, path: Path):
    """Render saved LPSE datasets directly, without running a simulation."""
    path.mkdir(parents=True, exist_ok=True)
    h = series.attrs
    t = series[T].values
    late = series.sel({T: slice(h["fit_start_ps"], None)})
    metrics = {key: float(series[key][-1]) for key in COLUMNS[:-2]}
    for label in ("band", "center"):
        slope, err = growth(late[T].values, late[f"{label}_amplitude"].values)
        metrics[f"{label}_growth_per_ps"] = slope
        metrics[f"{label}_slope_stderr"] = err
    metrics.update(
        late_em_mean=float(late.em_fraction.mean()),
        late_em_std=float(late.em_fraction.std()),
        late_shift_rad_ps=float(late.shift_rad_ps.mean()),
        late_overlap=float(late.overlap.mean()),
    )

    fig = Figure(figsize=(11, 7), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True).ravel()
    fig.suptitle(
        f"Single speckle  •  f/{h['f_number']:g}  •  {h['laser_intensity']}  •  "
        f"final EM fraction {metrics['em_fraction']:.2%}",
        fontsize=15,
    )
    for data, label in ((series.band_amplitude, "Low-k band"), (series.center_amplitude, "Fixed center")):
        (data / data[0]).plot.line(ax=axes[0], yscale="log", label=label)
    axes[0].set_ylabel("Amplitude / initial")
    axes[0].legend()
    axes[0].set_title(
        f"Growth (1/ps)   band {metrics['band_growth_per_ps']:.3f}   •   center {metrics['center_growth_per_ps']:.3f}",
        fontsize=10,
    )
    for data, key in ((series.em_fraction, "cutoff_rad_um"), (series.comparison_fraction, "comparison_rad_um")):
        (100 * data).plot.line(ax=axes[1], label=f"|k| < {h[key]:g} rad/µm")
    (100 * series.em_fraction_nonzero).plot.line(ax=axes[1], linestyle="--", label="Primary band excluding k = 0")
    axes[1].set_ylabel("Transverse power (%)")
    axes[1].legend()
    axes[1].set_title(
        f"Late EM fraction   {metrics['late_em_mean']:.2%}   •   SD {100 * metrics['late_em_std']:.3f} pp", fontsize=10
    )
    series.ky_rms_rad_um.plot.line(ax=axes[2])
    axes[2].set_ylabel("RMS ky (rad/µm)")
    series.shift_rad_ps.plot.line(ax=axes[3])
    axes[3].set_ylabel("Wrapped frequency shift (rad/ps)")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.axvspan(h["fit_start_ps"], t[-1], color="teal", alpha=0.09)
    for ax in axes[:2]:
        ax.set_xlabel("")
    for ax in axes[2:]:
        ax.set_xlabel("Time (ps)   •   shaded fit window")
    fig.savefig(path / "history.png", dpi=145)

    maps = [space.final_longitudinal_power, space.final_transverse_power]
    for name, power in zip(("longitudinal", "transverse"), maps, strict=True):
        if power.sum() > 0:
            for axis, coord in (("x", space[X]), ("y", space[Y])):
                mean = (coord * power).sum() / power.sum()
                metrics[f"{name}_{axis}_mean_um"] = float(mean)
                metrics[f"{name}_{axis}_sigma_um"] = float(np.sqrt(((coord - mean) ** 2 * power).sum() / power.sum()))
    fig = Figure(figsize=(12, 4), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    fig.suptitle(f"f/{h['f_number']:g}  •  {t[-1]:g} ps  •  daughter power at |k| < {h['cutoff_rad_um']:g} rad/µm")
    for ax, data, label in zip(
        axes, [abs(space.e0_y) ** 2, *maps], ["Prescribed pump", "Longitudinal", "Transverse"], strict=False
    ):
        scale = data.max() if ax is axes[0] else max(a.max() for a in maps)
        image = (data / scale).plot.pcolormesh(
            ax=ax, x=X, y=Y, add_labels=False, add_colorbar=False, cmap="inferno", vmin=0, vmax=1, shading="auto"
        )
        ax.set(title=label, xlabel="x (µm)", aspect="equal")
    axes[0].set_ylabel("y (µm)")
    fig.colorbar(image, ax=axes, label="Relative power (shared daughter scale)")
    fig.savefig(path / "localization.png", dpi=145)
    # Show the full spectrum around the diagnostic band to reveal cutoff sensitivity.
    fig = Figure(figsize=(10, 4.8), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    kx, ky = spectral[KX].values, spectral[KY].values
    power_k = [spectral.longitudinal, spectral.transverse]
    peak = max(float(power.max()) for power in power_k)
    phi = np.linspace(0, 2 * np.pi, 361)
    limit = min(max(abs(kx)), max(abs(ky)), 1.6 * max(h["cutoff_rad_um"], h["comparison_rad_um"]))
    for ax, power, name in zip(axes, power_k, ("Longitudinal", "Transverse"), strict=True):
        db = 10 * np.log10((power / peak).clip(min=1e-10))
        image = db.plot.pcolormesh(
            ax=ax,
            x=KX,
            y=KY,
            add_labels=False,
            add_colorbar=False,
            vmin=-60,
            vmax=0,
            cmap="magma",
            shading="auto",
        )
        for radius, style in ((h["cutoff_rad_um"], "-"), (h["comparison_rad_um"], "--")):
            ax.plot(radius * np.cos(phi), radius * np.sin(phi), style, color="cyan", lw=0.8, label=f"{radius:g} rad/µm")
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xlabel="kx (rad/µm)", title=name)
    axes[0].legend(loc="upper left", facecolor="#181329", labelcolor="white", fontsize=8)
    axes[0].set_ylabel("ky (rad/µm)")
    fig.colorbar(image, ax=axes, label="Power relative to full-spectrum peak (dB)")
    fig.suptitle(f"f/{h['f_number']:g}  •  {t[-1]:g} ps  •  spectral power near the daughter band")
    fig.savefig(path / "spectrum.png", dpi=145)
    return metrics
