"""Static periodic illumination on the RES-187 ramp. Coordinates in microns."""

import json
import shutil
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from astropy.units import Quantity

from ..core.angular import planar_pump
from ..core.combined import longitudinal_transverse
from .base import BaseLPSE2D
from .hfhi import SingleSpeckleHFHI


class WideHFHI(SingleSpeckleHFHI):
    geometry_keys = ("real_f", "noise_rms")
    jit_compile = False  # Host loop streams reduced snapshots off device.

    def get_solver_quantities(self):
        BaseLPSE2D.get_solver_quantities(self)
        g, h = self.cfg["grid"], self.cfg["hfhi"]
        self.x = g["x"] - g["xmax"] + 60
        density = 0.205 + (self.x + 60) / (4 * h["scale_length_um"])
        np.testing.assert_allclose(density.mean(), h["central_density_nc"])
        np.testing.assert_allclose([g["dx"], g["dy"], g["dt"]], [0.125, 0.125, 0.0005])
        if g["nx"] * g["dx"] != g["xmax"] or g["ny"] * g["dy"] != 2 * g["ymax"]:
            raise ValueError("Unexpected grid rounding")
        g["background_density"] = jnp.broadcast_to(jnp.asarray(density[:, None]), (g["nx"], g["ny"]))
        dist = np.minimum(g["x"], g["xmax"] - g["x"])
        cap = np.maximum(0, 1 - dist / h["absorber_x_um"]) ** 3
        g["combined_absorbing_boundaries"] = jnp.asarray(np.exp(-g["dt"] * h["absorber_rate_per_ps"] * cap[:, None]))

        if "dark_start_um" in h:
            edge = h["dark_start_um"]
            if not 0 < h["taper_start_um"] < edge < g["ymax"] or h["edge_rate_per_ps"] <= 0:
                raise ValueError("Require a flat core, smooth taper and dark absorbing layer")
            u = np.maximum(0, (abs(g["y"]) - edge) / (g["ymax"] - edge))
            g["combined_absorbing_boundaries"] *= jnp.asarray(np.exp(-g["dt"] * h["edge_rate_per_ps"] * u**3))[None, :]

    def init_state_and_args(self):
        g, h, u = self.cfg["grid"], self.cfg["hfhi"], self.cfg["units"]
        nx, ny = g["nx"], g["ny"]
        wl = Quantity(u["laser_wavelength"]).to_value("um")
        mask = abs(np.fft.fftfreq(ny, g["dy"]) * wl) <= 1 / (2 * h["real_f"])
        phase = np.random.default_rng(h["phase_seed"]).uniform(0, 2 * np.pi, ny)
        incident = np.ones(ny) if h["plane"] else np.fft.ifft(mask * np.exp(1j * phase)) * ny / np.sqrt(mask.sum())
        e, b, loss = planar_pump(self.x, g["dy"], wl, -60, 0.205, 1 / (4 * h["scale_length_um"]), incident)
        self.flux = (e[..., 1] * b.conj()).real
        np.testing.assert_allclose(self.flux.mean(axis=1), 1, atol=1e-10, rtol=0)
        if "dark_start_um" in h:
            # Window after WKB propagation to preserve every interior speckle exactly.
            start = h["taper_start_um"]
            fraction = np.clip((abs(g["y"]) - start) / (h["dark_start_um"] - start), 0, 1)
            envelope = 0.5 * (1 + np.cos(np.pi * fraction))
            e *= envelope[None, :, None]
            self.flux *= envelope[None, :] ** 2
        scale = u["derived"]["E0_source"]
        self.pump = jnp.asarray(np.pad(e, ((0, 0), (0, 0), (0, 1))) * scale)
        # Draw rows from the high-density end so the shorter run is an exact crop.
        rng = np.random.default_rng(h["noise_seed"])
        noise = rng.standard_normal((nx, ny, 2, 2)).view(np.complex128)[::-1, ..., 0]
        self.state = jnp.asarray(np.pad(noise, ((0, 0), (0, 0), (0, 1))) * scale * h["noise_rms"] / 2)
        if self.state.dtype != jnp.complex128 or loss > 1e-20:
            raise ValueError("Need complex128 and all pump harmonics")

    def __call__(self, trainable_modules, args=None):
        s = self.solver
        g, h = self.cfg["grid"], self.cfg["hfhi"]
        low = s.k_sq < h["cutoff_rad_um"] ** 2
        edge = jnp.maximum(abs(s.kx[:, None]), abs(s.ky[None, :])) > 0.95 * g["low_pass_filter"] * np.pi / g["dx"]

        @jax.jit
        def advance(field, pump, start):
            def step(i, f):
                return s(i * s.dt, {"E1": f, "E0": pump}, {}, E0_fn=lambda t: pump)[1]

            return jax.lax.fori_loop(start, start + self.sample, step, field)

        @jax.jit
        def measure(field):
            longitudinal, transverse = longitudinal_transverse(field, s.kx, s.ky, s.one_over_k_sq)
            p = jnp.sum(abs(longitudinal) ** 2 + abs(transverse) ** 2, axis=-1)
            power = jnp.sum(abs(field) ** 2, axis=-1)
            profile = power.sum(0)
            width = g["dy"] * profile.sum() ** 2 / jnp.sum(profile**2)
            wall = (g["x"] < h["absorber_x_um"]) | (g["x"] > g["xmax"] - h["absorber_x_um"])
            stats = jnp.array(
                [
                    jnp.sqrt(power.mean()),
                    width,
                    jnp.sum(p * edge) / p.sum(),
                    jnp.sum(power * wall[:, None]) / power.sum(),
                ]
            )

            def component(spec, band):
                fk = spec * band[..., None]
                a = jnp.sum(abs(jnp.fft.ifft2(fk, axes=(0, 1))) ** 2, axis=-1)
                return (a.reshape(s.nx // 4, 4, s.ny // 4, 4).mean((1, 3)), jnp.sum(abs(fk) ** 2, axis=(0, 2)))

            pairs = [
                component(transverse, low),
                component(longitudinal, low),
                component(longitudinal, ~low),
                component(transverse, ~low),
            ]
            return stats, jnp.stack([a for a, b in pairs]), jnp.stack([b for a, b in pairs])

        field = self.state
        rows, frames, spectra = [], [], []
        for i in range(0, self.steps + 1, self.sample):
            if i:
                start = time.monotonic()
                field = advance(field, self.pump, i - self.sample).block_until_ready()
                elapsed = time.monotonic() - start
            row, frame, ky = measure(field)
            rows.append(np.asarray(row))
            if not np.isfinite(rows[-1]).all():
                raise FloatingPointError(i)
            spectra.append(np.asarray(ky))
            if i % self.snapshot == 0:
                frames.append(np.asarray(frame))
            if i == 2 * self.sample:
                self.probe = {
                    "seconds": elapsed,
                    "steps": self.sample,
                    "device": str(jax.devices()[0]),
                    "memory": jax.devices()[0].memory_stats(),
                    "estimated_seconds": elapsed * self.steps / self.sample,
                }
                print(self.probe, flush=True)
                (self.output / "probe.json").write_text(json.dumps(self.probe))
            if i % (10 * self.sample) == 0:
                print(i, rows[-1], flush=True)
        return {
            "steps": i,
            "t": np.arange(len(rows)) * self.sample * s.dt,
            "stats": np.stack(rows),
            "frames": np.stack(frames),
            "ky_power": np.stack(spectra),
            "flux": self.flux,
            "x": self.x,
            "y": g["y"],
            "ky": g["ky"],
            "frame_dt": self.snapshot * s.dt,
        }

    def post_process(self, run_output, td):
        path = self.output / "fields.npz"
        np.savez(path, **run_output)
        for p in (path, self.output / "probe.json"):
            shutil.copy2(p, Path(td) / p.name)
        t = run_output["t"]
        fit = t >= self.cfg["hfhi"]["fit_start_ps"]
        rate = np.polyfit(t[fit], np.log(run_output["stats"][fit, 0]), 1)[0]
        return {"metrics": {"amplitude_rate_per_ps": float(rate), "final_ps": float(t[-1])}}
