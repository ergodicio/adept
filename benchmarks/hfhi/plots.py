from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure


def plot(root):
    rcParams.update(
        {
            "font.size": 10,
            "text.color": "#17314a",
            "axes.labelcolor": "#17314a",
            "xtick.color": "#375067",
            "ytick.color": "#375067",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#aabac5",
        }
    )
    m = pd.read_csv(root / "modes.csv").query("seed_y==0").reset_index(drop=True)
    n = pd.read_csv(root / "overlaps.csv")
    d = (
        pd.read_csv(root / "dmd.csv")
        .query("rank==5 and start_ps==2")
        .groupby("name")
        .nth(1)
        .set_index("name")
        .loc[m.name]
    )
    teal = "#02786e"
    gold = "#bb501d"
    fig = Figure(figsize=(12, 7.5), dpi=140)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.82, bottom=0.1, hspace=0.49, wspace=0.25)
    fig.text(0.035, 0.927, "The dominant pattern persists through equal polarization", weight="bold", fontsize=18)
    fig.text(
        0.035,
        0.872,
        "RES-245   /   Centered seed   •   40 × 40 µm   •   4 ps   •   |k| < 5 rad/µm",
        fontsize=12,
        color="#50647a",
    )
    axes = fig.subplots(2, 2)
    a, b, c, e = axes.ravel()
    for ax, title in zip(
        axes.ravel(),
        [
            "Transverse power (%)",
            "Complex field overlap at 4 ps",
            "Amplitude growth (1/ps)",
            "Envelope frequency shift (rad/ps)",
        ],
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        if ax != b:
            ax.set_xticks([3, 5, 5.6, 8, 8.5, 12], ["3", "5", "5.6", "8", "8.5", "12"])
            ax.set_xlim(2.6, 12.4)
            ax.axvspan(8, 8.5, color="#e0ebed")
            ax.grid(axis="y", alpha=0.2)
            ax.set_xlabel("Pump f-number")
    a.axhline(50, lw=1, ls="--", color="#64748b")
    a.plot(m.f, m.em_pct, "o-", color=teal)
    a.set_ylim(15, 70)
    for f, offset in [(8, (-50, 10)), (8.5, (8, -16))]:
        pct = m.loc[m.f == f, "em_pct"].item()
        a.annotate(f"{pct:.2f}%", (f, pct), offset, textcoords="offset points")
    c.plot(m.f, m.growth_band_ps, "o-", color=teal, label="Dominant")
    c.plot(m.f, d.growth, "s--", color=gold, label="Secondary fit")
    c.legend(frameon=False, loc="upper left", ncol=2)
    c.set_ylim(0.25, 5)
    e.plot(m.f, m.shift_rad_ps, "o-", color=teal)
    e.set_ylim(-48.2, -47.6)
    e.ticklabel_format(axis="y", useOffset=False)
    mat = np.eye(len(m))
    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            mat[i, j] = mat[j, i] = n[(n.a == m.name[i]) & (n.b == m.name[j])].band.iloc[0]
    b.imshow(
        mat,
        vmin=0.7,
        vmax=1,
        cmap=LinearSegmentedColormap.from_list("overlap", ["#f5f7fa", "#addbd4", "#00665e"]),
        aspect="auto",
    )
    for i in range(len(m)):
        for j in range(len(m)):
            b.text(
                j,
                i,
                f"{mat[i, j]:.3f}" if i != j else "1",
                ha="center",
                va="center",
                color="white" if mat[i, j] > 0.93 else "#172e46",
            )
    b.set_xticks(range(len(m)), [f"f/{f:g}" for f in m.f])
    b.set_yticks(range(len(m)), [f"f/{f:g}" for f in m.f])
    fig.savefig(root / "continuity.png")
    fig = Figure(figsize=(13, 6.4), dpi=140)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.13, top=0.78, hspace=0.13, wspace=0.12)
    fig.text(0.035, 0.913, "Low-k daughter power as the pump widens", weight="bold", fontsize=18)
    fig.text(
        0.035,
        0.85,
        "Each column shares one peak for both projections. Color shows power from −30 dB (black) to 0 dB (white).",
        color="#50647a",
        fontsize=11,
    )
    axes = fig.subplots(2, len(m))
    for i, row in m.iterrows():
        with xr.open_dataset(root / row["name"] / "binary/fields.xr", engine="h5netcdf") as ds:
            parts = [ds["final_" + k + "_power"].values for k in ("longitudinal", "transverse")]
            peak = np.max(parts)
            for j, p in enumerate(parts):
                ax = axes[j, i]
                ax.imshow(
                    10 * np.log10(np.maximum(p.T / peak, 1e-6)),
                    extent=(-20, 20, -20, 20),
                    origin="lower",
                    cmap="inferno",
                    vmin=-30,
                    vmax=0,
                )
                ax.set_xlim(-12, 8)
                ax.set_ylim(-10, 10)
                ax.set_xticks([-10, -5, 0, 5])
                ax.set_yticks([-10, -5, 0, 5, 10])
                ax.tick_params(labelleft=i == 0, labelbottom=j == 1, labelsize=9, length=2)
                if j == 0:
                    ax.set_title(f"f/{row.f:g}  ·  {row.em_pct:.1f}% EM", fontsize=10)
                if i == 0:
                    ax.set_ylabel(["Longitudinal", "Transverse"][j] + "\ny (µm)")
    fig.text(0.51, 0.08, "x (µm)", ha="center")
    fig.savefig(root / "maps.png", bbox_inches="tight", pad_inches=0.2)

    runs = pd.read_csv(root / "runs.csv").set_index("name")
    rows = runs.to_dict("records")
    groups = {
        xi: sorted([r for r in rows if r["xi"] == xi and not r["seed"] and r["end"] == 4], key=lambda r: r["row"])
        for xi in (1, 0.7)
    }
    colors = ["#006863", "#ae471c"]

    def variation(r):
        return r["em"] - groups[r["xi"]][0]["em"]

    fig = Figure(figsize=(11, 5.6), dpi=150)
    ax = fig.subplots()
    fig.subplots_adjust(left=0.24, right=0.91, bottom=0.18, top=0.78)
    fig.text(0.035, 0.92, "Does matched ξ predict the same polarization?", fontsize=18, weight="bold", color="#1e3448")
    fig.text(
        0.035,
        0.855,
        "Change in low-k EM fraction relative to the reference plasma at each ξ, after 4 ps",
        fontsize=12,
        color="#40566c",
    )
    limit = max([3.1] + [abs(variation(r)) for g in groups.values() for r in g])
    ax.set_xlim(-1.28 * limit, 1.28 * limit)
    ax.axvspan(-3, 3, color="#e8eef3")
    ax.axvspan(-2, 2, color="#c9d8e6")
    ax.axvline(0, color="#798791", lw=1)
    ax.set_ylim(3.6, -0.65)
    for color, (xi, g), dy in zip(colors, groups.items(), [-0.135, 0.135], strict=True):
        for i, r in enumerate(g[1:]):
            v = variation(r)
            ax.hlines(i + dy, 0, v, color=color, lw=2)
            ax.scatter(v, i + dy, s=58, color=color, zorder=3, label=f"ξ = {xi:g}" if i == 0 else None)
            ax.annotate(
                f"{v:+.2f}",
                (v, i + dy),
                xytext=(7 if v >= 0 else -7, 0),
                textcoords="offset points",
                ha="left" if v >= 0 else "right",
                va="center",
                fontsize=10,
                color=color,
            )
    ax.set_yticks(range(4), ["2, 800, 3.5, 400", "4, 500, 4.5, 325", "3, 600, 3, 351", "3, 600, 4, 450"])
    fig.text(0.04, 0.79, "I₁₄, Lₙ (µm), Tₑ (keV), λ (nm)", fontsize=10, color="#40566c")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9)
    ax.grid(axis="x", alpha=0.18)
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.08, 1.01))
    fig.text(
        0.035,
        0.04,
        "Percentage points     •     Darker band ±2 practical tolerance     •     Lighter band ±3 numerical allowance",
        fontsize=10,
        color="#40566c",
    )
    fig.savefig(root / "matched.png")

    fig = Figure(figsize=(11, 4.6), dpi=150)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.75, bottom=0.16, wspace=0.48)
    fig.text(0.04, 0.9, "Sensitivity of transverse power at 4 ps", fontsize=17, weight="bold")
    for ax, names, labels, title in zip(
        fig.subplots(1, 2),
        [["width-", "grid-", "substeps-", "absorber-", "seed-"], ["box32x40", "box48x40", "box40x48"]],
        [["Wider box", "Finer grid", "Light substeps", "Absorber", "Offset seed"], ["32 × 40", "48 × 40", "40 × 48"]],
        ["Relative to 32 × 24 µm", "Relative to 40 × 40 µm"],
        strict=True,
    ):
        ax.axvline(0, color="#94a3b8")
        for f, offset, color in [(5, -0.13, teal), (12, 0.13, gold)]:
            ax.scatter(
                [runs.loc[f"{k}f{f}", "vs_reference_pp"] for k in names],
                np.arange(len(names)) + offset,
                label=f"f/{f}",
                color=color,
            )
        ax.set_yticks(range(len(names)), labels)
        ax.invert_yaxis()
        ax.set_xlabel("Change in percentage points")
        ax.set_title(title, loc="left", pad=12)
        ax.legend(frameon=False, loc="lower left")
    fig.savefig(root / "controls.png")
