"""Prescribed single-speckle experiment on LPSE's spectral combined envelope."""

import jax
import jax.numpy as jnp
import numpy as np
from astropy.units import Quantity

from ..core.combined import CombinedSolver, longitudinal_transverse
from .base import BaseLPSE2D


class SingleSpeckleHFHI(BaseLPSE2D):
    """Linear, undamped TPD + SRS with an imposed monochromatic Ey pump."""

    geometry_keys = ("f_number", "seed_sigma_um", "pump_half_length_um", "absorber_y_um")

    def __init__(self, cfg):
        super().__init__(cfg)
        h, g = cfg["hfhi"], cfg["grid"]
        if any(k in cfg for k in ("drivers", "terms", "density")) or cfg["units"]["envelope density"] != 0.25:
            raise ValueError("HFHI fixes the drivers, terms and density model at quarter-critical carrier")
        for key in (
            *self.geometry_keys,
            "scale_length_um",
            "absorber_x_um",
            "cutoff_rad_um",
            "comparison_rad_um",
        ):
            if not np.isfinite(h[key]) or h[key] <= 0:
                raise ValueError(f"{key} must be positive")
        if not 0 < h["central_density_nc"] < 1 or h["absorber_rate_per_ps"] < 0:
            raise ValueError("Require subcritical central density and nonnegative absorption")
        # LPSE uses uniform geometry to set xmax independently of the imposed ramp.
        cfg["density"] = {"basis": "uniform", "val": h["central_density_nc"]}
        cfg["terms"] = {
            "zero_mask": True,
            "light": {"solver": "spectral", "pump_depletion": False},
            "epw": {
                "solver": "combined",
                "linear": True,
                "density_gradient": True,
                "boundary": {"x": "periodic", "y": "periodic"},
                "damping": {"collisions": False, "landau": False},
                "source": {"tpd": True, "srs": True, "noise": False},
            },
        }
        # Standard LPSE setup expects driver geometry even for a supplied E0_fn.
        cfg["drivers"] = {
            "E0": {
                "envelope": {
                    "tw": g["tmax"],
                    "tc": "0ps",
                    "tr": g["dt"],
                    "xr": g["dx"],
                    "xc": "0um",
                    "xw": g["xmax"],
                    "yr": g["dx"],
                    "yc": "0um",
                    "yw": g["ymax"],
                }
            }
        }
        g.update(boundary_width="3um", boundary_abs_coeff=1e4, tmin="0ps")

    def get_derived_quantities(self):
        g, save = self.cfg["grid"], self.cfg["save"]
        duration = Quantity(g["tmax"]).to_value("ps")
        super().get_derived_quantities()
        # LPSE includes an extra endpoint in nt. Use exactly the requested duration.
        self.steps = round(duration / g["dt"])
        self.sample, self.snapshot = save["diagnostic_steps"], save["field_steps"]
        if (
            not all(type(v) is int and v > 0 for v in (self.sample, self.snapshot))
            or self.snapshot % self.sample
            or self.steps % self.snapshot
            or not np.isclose(self.steps * g["dt"], duration, rtol=1e-10, atol=0)
        ):
            raise ValueError("Require integer diagnostic_steps dividing field_steps dividing tmax/dt")
        if not 0 <= self.cfg["hfhi"]["fit_start_ps"] <= duration - 2 * self.sample * g["dt"]:
            raise ValueError("fit_start_ps must leave at least three samples")
        g.update(nt=self.steps + 1, tmax=duration)

    def get_solver_quantities(self):
        super().get_solver_quantities()
        g, h, u = self.cfg["grid"], self.cfg["hfhi"], self.cfg["units"]
        x = np.asarray(g["x"])[:, None] - g["xmax"] / 2
        y = np.asarray(g["y"])[None, :]
        n = h["central_density_nc"]
        density = n + x / (4 * h["scale_length_um"]) + 0 * y
        ax, ay = h["absorber_x_um"], h["absorber_y_um"]
        if ax >= g["xmax"] / 2 or ay >= g["ymax"] or density.min() <= 0 or density.max() >= 1:
            raise ValueError("Need subcritical ramp and interior clear of absorbers")
        cap = (
            np.maximum(0, (abs(x) - g["xmax"] / 2 + ax) / ax) ** 3 + np.maximum(0, (abs(y) - g["ymax"] + ay) / ay) ** 3
        )
        g["background_density"] = jnp.asarray(density)
        g["combined_absorbing_boundaries"] = jnp.asarray(np.exp(-g["dt"] * h["absorber_rate_per_ps"] * cap))
        wavelength = Quantity(u["laser_wavelength"]).to_value("um")
        carrier = u["derived"]["E0_source"] * np.exp(1j * 2 * np.pi / wavelength * np.sqrt(1 - n) * x)
        self.pump_y = (
            carrier
            * np.exp(-((x / h["pump_half_length_um"]) ** 24))
            * np.exp(-0.5 * (y / (wavelength * h["f_number"])) ** 2)
        )
        self.seed_y = np.exp(-0.5 * ((x - h["seed_x_um"]) ** 2 + (y - h["seed_y_um"]) ** 2) / h["seed_sigma_um"] ** 2)

    def init_state_and_args(self):
        def ey(a):
            zero = jnp.zeros_like(a)
            return jnp.stack([zero, a, zero], axis=-1).astype(jnp.complex128)

        self.state = ey(self.seed_y)
        self.pump = ey(self.pump_y)

    def init_diffeqsolve(self):
        self.solver = CombinedSolver(self.cfg)

    def init_modules(self):
        return {}

    def __call__(self, trainable_modules, args=None):
        s, h = self.solver, self.cfg["hfhi"]
        band = s.k_sq < h["cutoff_rad_um"] ** 2
        other = s.k_sq < h["comparison_rad_um"] ** 2
        center = (s.nx // 2, s.ny // 2)

        def tick(i, field):
            return s(i * s.dt, {"E1": field, "E0": self.pump}, {}, E0_fn=lambda t: self.pump)[1]

        def measure(field):
            longitudinal, transverse = longitudinal_transverse(field, s.kx, s.ky, s.one_over_k_sq)
            spectrum = longitudinal + transverse
            p = jnp.sum(abs(spectrum) ** 2, axis=-1)
            q = jnp.sum(abs(transverse) ** 2, axis=-1)
            power = jnp.sum(p * band)
            nonzero = band & (s.k_sq > 0)
            filtered = spectrum * band[..., None]
            local = jnp.linalg.norm(jnp.fft.ifft2(filtered, axes=(0, 1))[center])
            return filtered, jnp.array(
                [
                    jnp.sqrt(power),
                    local,
                    jnp.sum(q * band) / power,
                    jnp.sum(q * other) / jnp.sum(p * other),
                    jnp.sqrt(jnp.sum(p * band * s.ky[None, :] ** 2) / power),
                    p[0, 0] / power,
                    jnp.sum(q * nonzero) / jnp.sum(p * nonzero),
                ]
            )

        def sample(carry, _):
            i, field, previous = carry
            field = jax.lax.fori_loop(i, i + self.sample, tick, field)
            filtered, row = measure(field)
            overlap = jnp.vdot(previous, filtered) / (jnp.linalg.norm(previous) * row[0])
            return (i + self.sample, field, filtered), (row, overlap)

        def snapshot(carry, _):
            carry, history = jax.lax.scan(sample, carry, None, length=self.snapshot // self.sample)
            return carry, (carry[1], history)

        first, initial = measure(self.state)
        _, (fields, (rows, overlaps)) = jax.lax.scan(
            snapshot, (0, self.state, first), None, length=self.steps // self.snapshot
        )
        return {
            "fields": jnp.concatenate([self.state[None], fields]),
            "history": jnp.vstack([initial, rows.reshape(-1, initial.size)]),
            "overlap": overlaps.ravel(),
        }

    def post_process(self, run_output, td):
        from ..hfhi_diagnostics import report

        return report(self.cfg, self.pump_y, run_output, td)
