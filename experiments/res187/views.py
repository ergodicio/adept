"""Full-width and peak-centred maps for RES-187."""

import matplotlib.pyplot as plt
import numpy as np

plt.style.use("default")


def views(a, title, label, path, center=None, dx=0.125, right=60, vmax=None):
    nx, ny = a.shape
    width = ny * dx
    i = a.max(axis=0).argmax() if center is None else center
    j = np.arange(i - round(25 / dx), i + round(25 / dx))
    high = a.max() if vmax is None else vmax
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(13, 4), width_ratios=[3, 1], layout="constrained", sharey=True)
    for ax, data, lo, hi in [
        (full, a, -width / 2, width / 2),
        (zoom, a[:, j % ny], j[0] * dx - width / 2, (j[-1] + 1) * dx - width / 2),
    ]:
        im = ax.imshow(
            data,
            origin="lower",
            extent=(lo, hi, right - nx * dx, right),
            aspect="auto",
            cmap="inferno",
            vmin=0,
            vmax=high,
            interpolation="nearest",
        )
        ax.set_xlabel("Transverse position y (µm)")
    full.set_ylabel("Propagation x (µm)")
    full.set_title(title, loc="left", weight="bold")
    zoom.set_title("50 µm detail", loc="left")
    for bound in (j[0], j[-1]):
        full.axvline((bound % ny) * dx - width / 2, color="cyan", lw=0.9, ls="--")
    fig.colorbar(im, ax=[full, zoom], label=label, shrink=0.9)
    fig.savefig(path, dpi=160)
    plt.close(fig)
