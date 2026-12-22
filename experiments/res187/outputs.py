"""Named diagnostics, time facets and physical lineouts for the RES-187 deck."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from PIL import Image

COMPONENTS = ("light_low", "plasma_low", "plasma_high", "light_high")
SCALARS = ("rms", "participation", "cutoff_fraction", "wall_fraction")


def diagnostics(d, attrs):
    t, x, y = d["t"], d["x"], d["y"]
    ds = xr.Dataset(
        coords={
            "time": ("time", t, {"units": "ps"}),
            "frame": ("frame", np.arange(len(d["frames"])) * d["frame_dt"], {"units": "ps"}),
            "x": ("x", x, {"units": "um"}),
            "y": ("y", y, {"units": "um"}),
            "xc": ("xc", x.reshape(-1, 4).mean(1), {"units": "um"}),
            "yc": ("yc", y.reshape(-1, 4).mean(1), {"units": "um"}),
            "ky": ("ky", d["ky"], {"units": "rad/um"}),
            "component": list(COMPONENTS),
        },
        attrs={**attrs, "steps": int(d["steps"]), "frame_dt_ps": float(d["frame_dt"])},
    )
    ds["flux"] = (("x", "y"), d["flux"], {"units": "incident mean"})
    ds["frames"] = (("frame", "component", "xc", "yc"), d["frames"], {"units": "code field squared"})
    ds["ky_power"] = (("time", "component", "ky"), d["ky_power"], {"units": "unnormalized FFT power summed over kx"})
    for i, (key, unit) in enumerate(zip(SCALARS, ("code field", "um", "1", "1"), strict=True)):
        ds[key] = ("time", d["stats"][:, i], {"units": unit})
    p = d["ky_power"].sum(-1)
    ds["light_fraction"] = ("time", p[:, 0] / (p[:, 0] + p[:, 1]), {"units": "low-k fraction"})
    ds["growth"] = ("time", np.gradient(np.log(ds.rms.values), t), {"units": "1/ps"})
    return ds


def read_case(root):
    """Read the current NetCDF format or a historical archive."""
    path = root / "binary" / "diagnostics.nc"
    if not path.exists():
        with np.load(root / "fields.npz") as z:
            return dict(z)
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        return {
            **{k: ds[k].values for k in ("frames", "flux", "ky_power", "ky", "x", "y")},
            "stats": np.column_stack([ds[k].values for k in SCALARS]),
            "t": ds.time.values,
            "steps": ds.attrs["steps"],
            "frame_dt": ds.attrs["frame_dt_ps"],
        }


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def facets(times):
    indices = np.linspace(0, len(times) - 1, min(8, len(times))).round().astype(int)
    rows = (len(indices) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(14, 3.4 * rows), squeeze=False, layout="constrained")
    for ax in axes.flat[len(indices) :]:
        ax.set_visible(False)
    return indices, fig, axes


def spacetime(root, name, t, z, a, label, unit):
    for log in (False, True):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        values = np.ma.log10(np.ma.masked_equal(abs(a), 0)) if log else a
        im = ax.pcolormesh(z, t, values, shading="auto", cmap="inferno")
        if not np.any(a):
            ax.text(0.5, 0.5, "All zero", transform=ax.transAxes, ha="center")
        ax.set(xlabel=label, ylabel="Time (ps)", title=name)
        fig.colorbar(im, label=f"log10 |{unit}|" if log else unit)
        save(fig, (root / "logplots" if log else root) / f"{name}.png")
    idx, fig, axes = facets(t)
    for ax, i in zip(axes.flat, idx, strict=False):
        ax.plot(z, a[i])
        ax.set(title=f"{t[i]:g} ps", xlabel=label, ylabel=unit)
    fig.suptitle(name)
    save(fig, root / "lineouts" / f"{name}.png")


def standard(ds, root):
    t = ds.time.values
    for key, v in ds.data_vars.items():
        if v.dims != ("time",):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
        axes[0].plot(t, v.values)
        if np.any(v.values):
            axes[1].semilogy(t, np.ma.masked_equal(abs(v.values), 0))
        else:
            axes[1].text(0.5, 0.5, "All zero", ha="center")
        for ax, title in zip(axes, (key, f"|{key}| · log scale"), strict=True):
            ax.set(xlabel="Time (ps)", ylabel=v.units, title=title)
        save(fig, root / "scalars" / f"{key}.png")
    fields = root / "fields"
    order = np.argsort(ds.ky.values)
    for n, key in enumerate(COMPONENTS):
        spacetime(
            fields,
            key + "_spectrum",
            t,
            ds.ky.values[order],
            ds.ky_power.values[:, n, order],
            "ky (rad/µm)",
            "FFT power",
        )
        ts = ds.frame.values
        a = ds.frames.values[:, n]
        idx, fig, axes = facets(ts)
        high = a[idx].max()
        for ax, i in zip(axes.flat, idx, strict=False):
            im = ax.pcolormesh(ds.yc, ds.xc, a[i], vmin=0, vmax=high or 1, cmap="inferno", shading="auto")
            ax.set(title=f"{ts[i]:g} ps", xlabel="y (µm)", ylabel="x (µm)")
        fig.suptitle(key if high else key + " · all zero")
        fig.colorbar(im, ax=axes.ravel().tolist(), label="Code field squared")
        save(fig, fields / f"{key}.png")
        mid = len(ds.xc) // 2
        spacetime(
            fields, f"{key}_x={float(ds.xc[mid]):g}um", ts, ds.yc.values, a[:, mid], "y (µm)", "Code field squared"
        )


def write_outputs(d, root, case, attrs):
    from .report import render

    root = Path(root)
    ds = diagnostics(d, attrs)
    path = root / "binary" / "diagnostics.nc"
    path.parent.mkdir(exist_ok=True, parents=True)
    ds.to_netcdf(path, engine="h5netcdf", encoding={"frames": {"chunksizes": (1, 1, len(ds.xc), len(ds.yc))}})
    with xr.open_dataset(path, engine="h5netcdf") as check:
        for key in ds.coords:
            xr.testing.assert_equal(ds[key], check[key])
        for key, v in ds.data_vars.items():
            if check[key].dims != v.dims:
                raise ValueError(key)
            for i in range(len(v)):
                row = check[key][i].values
                if not np.isfinite(row).all() or not np.array_equal(row, v.values[i]):
                    raise ValueError(f"Invalid saved {key} at {i}")
    standard(ds, root / "plots")
    render(d, root / "plots" / "specialized" / "hfhi", case)
    for png in (root / "plots").rglob("*.png"):
        with Image.open(png) as im:
            im.load()
