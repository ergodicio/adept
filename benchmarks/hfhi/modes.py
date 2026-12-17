"""Compare complex fields on identical meshes, allowing an arbitrary global phase."""

import itertools

import numpy as np
import pandas as pd
import xarray as xr

from .cases import MODES


def unit(z):
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def similarity(x, y):
    return abs((unit(x).conj() * unit(y)).sum(axis=-1))


def slope(t, z):
    return np.polyfit(t, np.log(np.linalg.norm(z, axis=-1)), 1)[0]


def dmd(z, t, g, omega, basis, name):
    # Remove a common growth and phase trend before truncated dynamic mode decomposition.
    # The frequency of subdominant fits remains ambiguous modulo 2*pi/dt.
    dt = t[1] - t[0]
    data = z.T * np.exp((-g + 1j * omega) * (t - t[0]))
    x, y = data[:, :-1], data[:, 1:]
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    for rank in [2, 3, 4, 5]:
        reduced = y @ vh[:rank].conj().T / s[:rank]
        val, w = np.linalg.eig(u[:, :rank].conj().T @ reduced)
        modes = unit((reduced @ w).T)
        weights = np.linalg.lstsq(modes.T, data, rcond=None)[0]
        order = np.argsort(-abs(weights[:, -1]))
        basis[name, t[0], rank] = modes[order[:2]]
        for i in order:
            yield {
                "start_ps": t[0],
                "rank": rank,
                "growth": g + np.log(abs(val[i])) / dt,
                "shift_alias": omega - np.angle(val[i]) / dt,
                "relative_amplitude_end": abs(weights[i, -1]) / np.linalg.norm(data[:, -1]),
                "overlap_final": similarity(modes[i], z[-1]),
            }


def modes(root, rows):
    def table(path, data):
        pd.DataFrame(data).to_csv(root / path, index=False)

    basis = {}
    allrows = []
    stored = {}
    fits = []
    test = []
    parity = []
    for name in MODES:
        r = rows[name]
        f = r["f"]
        a = root / name
        with xr.open_dataset(a / "binary/fields.xr", engine="h5netcdf") as d:
            t = d["t (ps)"].values
            np.testing.assert_allclose(t, np.arange(17) * 0.25)
            x, y = d["x (um)"].values, d["y (um)"].values
            if not stored:
                ref = (x, y, d.background_density.values)
            for value, expected in zip([x, y, d.background_density.values], ref, strict=True):
                np.testing.assert_array_equal(value, expected)
            np.testing.assert_array_equal(d.e1_z.values, 0)
            freq = np.fft.fftfreq(len(x), 0.125) * 2 * np.pi
            k2 = freq[:, None] ** 2 + freq[None, :] ** 2
            band = k2 < 25
            raw = np.stack([d.e1_x.values, d.e1_y.values], axis=1)
            z = np.fft.fft2(raw)[:, :, band]
            vec = z.reshape(len(t), -1)
            zones = {
                "band": vec,
                "k3": z[:, :, k2[band] < 9].reshape(len(t), -1),
                "nozero": z[:, :, k2[band] > 0].reshape(len(t), -1),
            }
            reflected = raw[:, :, :, ::-1] * np.array([-1, 1])[None, :, None, None]
            opposite = np.fft.fft2(0.5 * (raw - reflected))[:, :, band].reshape(len(t), -1)
            same = vec - opposite
            loc = {}
            for comp in ["longitudinal", "transverse"]:
                p = d["final_" + comp + "_power"].values
                for axis, coord in [("x", x[:, None]), ("y", y[None, :])]:
                    center = (p * coord).sum() / p.sum()
                    loc[comp + "_" + axis + "_um"] = center
                    loc[comp + "_" + axis + "_sigma_um"] = np.sqrt((p * (coord - center) ** 2).sum() / p.sum())
            del raw, reflected
        with xr.open_dataset(a / "binary/series.xr", engine="h5netcdf") as ds:
            np.testing.assert_allclose(np.linalg.norm(vec, axis=1), ds.band_amplitude.values[::25], rtol=1e-11)
            omega = ds.shift_rad_ps.values[-100:].mean()
            # Recover the alias branch using the dense 10 fs diagnostic.
            phase = np.angle(np.sum(vec[-5:-1].conj() * vec[-4:], axis=1))
            w = -phase / 0.25
            w += np.rint((omega - w) * 0.25 / (2 * np.pi)) * (2 * np.pi / 0.25)
            rate = slope(t[-5:], vec[-5:])
            sv = np.linalg.svd(unit(vec[-5:]), compute_uv=False)
            frac = (np.linalg.norm(opposite, axis=1) / np.linalg.norm(vec, axis=1)) ** 2
            row = dict(
                name=name,
                f=f,
                seed_y=r["seed"],
                em_pct=r["em"],
                em_k3_pct=r["k3"],
                em_window_pp=r["spread"],
                growth_band_ps=rate,
                growth_center_ps=r["center"],
                shift_rad_ps=omega,
                shift_dense_std=ds.shift_rad_ps.values[-100:].std(),
                shift_coarse_rad_ps=w.mean(),
                ky_rms=r["ky"],
                rank1_pct=100 * sv[0] ** 2 / (sv @ sv),
                opposite_pct=100 * frac[-1],
                temporal_min=min(similarity(vec[-5:], vec[-1])),
                **loc,
            )
            if r["seed"]:
                for begin in [1, 2, 2.5, 3]:
                    m = t >= begin
                    parity.append(
                        {
                            "name": name,
                            "start_ps": begin,
                            "same_rate": slope(t[m], same[m]),
                            "opposite_rate": slope(t[m], opposite[m]),
                            "opposite_fraction_start": frac[m][0],
                            "opposite_fraction_end": frac[-1],
                            "opposite_min_overlap": similarity(opposite[m], opposite[-1]).min(),
                        }
                    )
            for start in [1.0, 2.0]:
                m = t >= start
                fits.extend(dict(name=name, **u) for u in dmd(vec[m], t[m], rate, omega, basis, name))
            stored[name] = (row, zones)
            allrows.append(row)
    allrows.sort(key=lambda r: (r["f"], r["seed_y"]))
    table("modes.csv", allrows)
    table("dmd.csv", fits)
    table("parity.csv", parity)
    for i, r in enumerate(allrows):
        for q in allrows[i + 1 :]:
            entry = {"a": r["name"], "b": q["name"], "f1": r["f"], "f2": q["f"]}
            for key in stored[r["name"]][1]:
                v = similarity(stored[r["name"]][1][key][-5:], stored[q["name"]][1][key][-5:])
                entry[key] = v[-1]
                entry[key + "_min"] = v.min()
                entry[key + "_max"] = v.max()
            test.append(entry)
    table("overlaps.csv", test)
    branches = []
    central = [r for r in allrows if not r["seed_y"]]
    for a, b in itertools.pairwise(central):
        for start in [1.0, 2.0]:
            for rank in [2, 3, 4, 5]:
                u = basis[a["name"], start, rank]
                v = basis[b["name"], start, rank]
                matrix = abs(u.conj() @ v.T)
                branches.append(
                    {
                        "f1": a["f"],
                        "f2": b["f"],
                        "start": start,
                        "rank": rank,
                        "leading": matrix[0, 0],
                        "second": matrix[1, 1],
                        "lead_to_second": matrix[0, 1],
                        "second_to_lead": matrix[1, 0],
                    }
                )
    table("branch_overlaps.csv", branches)
