"""python -m experiments.res187.report ROOT, with ROOT/{long,short,wide,plane}/fields.npz."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

from .views import views


def movie(frames, dt, path):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set(xlabel="y (µm)", ylabel="x (µm)")
    im = ax.imshow(
        frames[0, 0], extent=(-500, 500, -60, 60), origin="lower", aspect="auto", cmap="magma", vmin=-5, vmax=0
    )
    fig.colorbar(im, label="log₁₀ intensity relative to frame maximum")
    fig.tight_layout(pad=2)
    writer = FFMpegWriter(fps=12, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(path), dpi=120):
        for i, f in enumerate(frames):
            a = f.sum(0)
            im.set_data(np.log10(np.maximum(a / a.max(), 1e-5)))
            ax.set_title(f"Projected daughter intensity   ·   {i * dt:.1f} ps", loc="left")
            writer.grab_frame()
    plt.close(fig)


def process(root, case, axes):
    with np.load(root / case / "fields.npz") as d:
        t, stats, ky, spec = d["t"], d["stats"], d["ky"], d["ky_power"]
        frames, flux, dt = d["frames"], d["flux"], float(d["frame_dt"])
    amp, w, edge, wall = stats.T
    fit = t >= 12
    rate = np.polyfit(t[fit], np.log(amp[fit]), 1)[0]
    p = spec.sum(-1)
    fem = p[:, 0] / (p[:, 0] + p[:, 1])
    for ax, values in zip(axes, [np.log(amp / amp[0]), np.gradient(np.log(amp), t), w, fem, wall, edge], strict=True):
        ax.plot(t, values, label=case)
    final = frames[-1]
    total = final.sum(0)
    ix = total.sum(1).argmax()
    iy = total[ix].argmax()
    x = 60 - (len(total) - ix - 0.5) * 0.5
    print(
        case,
        "rate",
        rate,
        "width",
        w[-1],
        "wall",
        wall[-1],
        "cutoff",
        edge[-1],
        "low-k transverse",
        fem[-1],
        "Tlow Llow Lhigh Thigh",
        p[-1] / p[-1].sum(),
        "peak density",
        0.23 + x / 2400,
        "low-k peak ky",
        ky[spec[-1, :2].sum(0).argmax()],
    )
    for i, name in enumerate(["Low-k light", "Low-k plasma", "High-k plasma"]):
        a = final[i]
        views(a / a.max(), case + "  ·  " + name + "  ·  16 ps", "Intensity / peak", root / f"{case}-{i}.png", iy, 0.5)
    if case == "wide":
        views(flux, "Wide pump at the daughter peak region", "Flux / mean", root / "pump-mode.png", 4 * iy)
        movie(frames, dt, root / "daughter.mp4")
    pump = flux.reshape(len(total), 4, total.shape[1], 4).mean((1, 3))[ix]
    y = (np.arange(len(pump)) + 0.5 - len(pump) / 2) * 0.5
    fig, (ax, lo, hi) = plt.subplots(3, 1, figsize=(12, 8), layout="constrained")
    for a, label in [(pump, "Pump"), (total[ix], "Daughters")]:
        ax.plot(y, a / a.max(), lw=1, label=label)
    ax.set(xlabel="y (µm)", ylabel="Fraction of peak", title=f"{case}  ·  density {0.23 + x / 2400:.5f} nc  ·  16 ps")
    ax.legend()
    for panel, a, title in [(lo, spec[:, :2].sum(1), "Low k"), (hi, spec[:, 2], "High-k plasma")]:
        idx = np.argsort(ky)
        if panel is lo:
            idx = idx[abs(ky[idx]) <= 5]
        rel = a[:, idx] / a[:, idx].max(1, keepdims=True)
        im = panel.imshow(
            np.log10(np.maximum(rel, 1e-6)),
            origin="lower",
            aspect="auto",
            extent=[ky[idx[0]], ky[idx[-1]], 0, t[-1]],
            vmin=-6,
            vmax=0,
            cmap="inferno",
        )
        panel.set(xlabel=title + "   $k_y$ (rad/µm)", ylabel="Time (ps)")
        fig.colorbar(im, ax=panel, label="log₁₀ relative power")
    fig.savefig(root / f"{case}-spectra.png", dpi=160)
    plt.close(fig)
    return total, flux, t, amp, w, fem


def compare_edges(root, results):
    """Compare projected intensities in the region with exactly matched illumination."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    interior = []
    for case, label, style in [("wide", "Periodic", "-"), ("absorb", "Taper + absorber", "--")]:
        total, flux, t, amp, w, fem = results[case]
        y = (np.arange(total.shape[1]) + 0.5) * 0.5 - 500
        profile = total.sum(0)
        interior.append(total[:, abs(y) < 400])
        print(case, "peak y", y[profile.argmax()], "outer power fraction", profile[abs(y) >= 400].sum() / profile.sum())
        axes[0, 0].semilogy(y, profile / profile.max(), style, label=label)
        axes[0, 1].plot(t, np.log(amp / amp[0]), style, label=label)
        axes[1, 0].semilogy(t, w, style, label=label)
        axes[1, 1].plot(t, fem, style, label=label)
    a, b = interior
    print("Interior intensity cosine similarity", np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    np.testing.assert_allclose(results["wide"][1][:, 800:7200], results["absorb"][1][:, 800:7200], atol=1e-12)
    axes[0, 0].set(
        xlabel="y (µm)", ylabel="Fraction of peak", ylim=(1e-10, 2), title="Final projected intensity integrated over x"
    )
    axes[0, 0].legend()
    for ax, title in zip(
        [axes[0, 1], axes[1, 0], axes[1, 1]],
        ["ln (RMS field / initial)", "Participation width (µm)", "Low-k transverse fraction"],
        strict=True,
    ):
        ax.set(xlabel="Time (ps)", title=title)
    fig.savefig(root / "edges.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained", sharex=True)
    cases = ["short", "long", "plane", "wide"]
    if (root / "absorb" / "fields.npz").exists():
        cases.append("absorb")
    results = {case: process(root, case, axes.flat) for case in cases}
    if "absorb" in results:
        compare_edges(root, results)
    for ax, title in zip(
        axes.flat,
        [
            "ln (RMS field / initial)",
            "Amplitude growth (1/ps)",
            "Participation width (µm)",
            "Low-k transverse fraction",
            "Power in x absorbers",
            "Power near spectral cutoff",
        ],
        strict=True,
    ):
        ax.set(title=title, xlabel="Time (ps)")
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    axes[0, 1].set_xlim(0.2, 16)
    fig.savefig(root / "growth.png", dpi=160)
