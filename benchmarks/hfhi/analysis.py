"""Recompute polarization from the independently saved complex fields."""

import re

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from .cases import PLASMAS
from .modes import modes, similarity


def validate_config(directory, cfg):
    # Earlier decks serialized integer quantities with a trailing decimal.
    actual = yaml.safe_load((directory / "config.yaml").read_text())

    def normalize(value):
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        return re.sub(r"^(-?\d+)\.0(?=[a-zA-Z])", r"\1", value) if isinstance(value, str) else value

    if normalize(actual) != normalize(cfg):
        raise ValueError(f"Unexpected run configuration for {directory.name}")


def verify_fields(a, s):
    with xr.open_dataset(a / "binary/fields.xr", engine="h5netcdf") as d:
        nx, ny = [d.sizes[k] for k in ["x (um)", "y (um)"]]
        dx, dy = (np.diff(d[key].values)[0] for key in ("x (um)", "y (um)"))
        kx = 2 * np.pi * np.fft.fftfreq(nx, dx)[:, None]
        ky = 2 * np.pi * np.fft.fftfreq(ny, dy)[None, :]
        k2 = kx**2 + ky**2
        np.testing.assert_allclose(d["t (ps)"], s["t (ps)"][::25])
        np.testing.assert_array_equal(d.e1_z.values, 0)
        ex, ey = [np.fft.fft2(v.values, axes=(1, 2)) for v in [d.e1_x, d.e1_y]]
        power = abs(ex) ** 2 + abs(ey) ** 2
        curl = abs(kx * ey - ky * ex) ** 2
        zero = power[:, 0, 0]
        for cutoff, col in ((3, "comparison_fraction"), (5, "em_fraction")):
            nz = (k2 > 0) & (k2 < cutoff**2)
            em = (curl[:, nz] / k2[nz]).sum(axis=1)
            denominator = power[:, nz].sum(axis=1)
            np.testing.assert_allclose((em + zero) / (denominator + zero), s[col][::25], atol=1e-12, rtol=1e-11)
        np.testing.assert_allclose(em / denominator, s.em_fraction_nonzero[::25], atol=1e-12, rtol=1e-11)
        np.testing.assert_allclose(zero / (zero + denominator), s.zero_mode_fraction[::25], atol=1e-12, rtol=1e-11)


def summarize(root, name, cfg):
    a = root / name
    validate_config(a, cfg)
    s = xr.load_dataset(a / "binary/series.xr", engine="h5netcdf")
    np.testing.assert_allclose(s["t (ps)"], np.arange(401) / 100)
    verify_fields(a, s)
    xi = 1 if name.startswith("xi1") else 0.7 if name.startswith("xi07") else 0
    row = int(name[-1]) if xi else 0
    intensity, length, temp, wave = PLASMAS[row - 1 if xi else 0]
    f = cfg["hfhi"]["f_number"]
    seed = cfg["hfhi"]["seed_y_um"]
    end = 4
    t = s["t (ps)"].values
    em = 100 * s.em_fraction.values

    def slope(v, lo, hi):
        mask = (t >= lo) & (t <= hi)
        return float(np.polyfit(t[mask], np.log(v.values[mask]), 1)[0])

    means = [float(em[t >= end - i].mean()) for i in [1.5, 1, 0.5]]
    return {
        "name": name,
        "xi": xi,
        "row": row,
        "f": f,
        "I14": intensity,
        "L": length,
        "T": temp,
        "wavelength": wave,
        "seed": seed,
        "end": end,
        "em": float(em[-1]),
        "nz": float(100 * s.em_fraction_nonzero[-1]),
        "zero": float(100 * s.zero_mode_fraction[-1]),
        "k3": float(100 * s.comparison_fraction[-1]),
        "spread": float(np.ptp(means)),
        "late": means[1],
        "swing": float(np.ptp(em[t >= end - 1])),
        "center": slope(s.center_amplitude, end - 1, end),
        "early": slope(s.center_amplitude, end - 1, end - 0.5),
        "last": slope(s.center_amplitude, end - 0.5, end),
        "band": slope(s.band_amplitude, end - 1, end),
        "ky": float(s.ky_rms_rad_um[-1]),
        "shift": float(s.shift_rad_ps.values[t >= end - 1].mean()),
        "overlap": float(s.overlap.values[t >= end - 1].min()),
    }


def field(root, name):
    with xr.open_dataset(root / name / "binary/fields.xr", engine="h5netcdf") as d:
        x, y = (d[k].values for k in ("x (um)", "y (um)"))
        kx, ky = [np.fft.fftfreq(len(v), 0.125) * 2 * np.pi for v in (x, y)]
        inside = kx[:, None] ** 2 + ky[None, :] ** 2 < 25
        xx, yy = [(v >= -10) & (v < 10) for v in (x, y)]
        a = np.stack([d[k][-5:].values for k in ("e1_x", "e1_y", "e1_z")])
        a = np.fft.ifft2(np.fft.fft2(a) * inside)[:, :, xx, :][:, :, :, yy]
        return x[xx], y[yy], a.transpose(1, 0, 2, 3).reshape(5, -1)


def analyze(root, configs):
    rows = {k: summarize(root, k, cfg) for k, cfg in configs.items()}
    for name, r in rows.items():
        if r["xi"]:
            ref = name[:-1] + "1"
        elif "-" in name:
            ref = "reference-" + name.split("-")[1]
        elif name.startswith("box"):
            ref = f"box40x40f{r['f']}"
            x, y, a = field(root, ref)
            xx, yy, b = field(root, name)
            np.testing.assert_allclose(x, xx, atol=1e-10)
            np.testing.assert_allclose(y, yy, atol=1e-10)
            v = similarity(a, b)
            r.update(interior_min=v.min(), interior_final=v[-1])
        else:
            continue
        r.update(
            reference=ref,
            vs_reference_pp=r["em"] - rows[ref]["em"],
            growth_change_pct=100 * (r["center"] / rows[ref]["center"] - 1),
        )
    pd.DataFrame(rows.values()).to_csv(root / "runs.csv", index=False)
    modes(root, rows)
