"""Host-side preparation of a prescribed monochromatic planar pump."""

import numpy as np


def planar_pump(
    x_um, dy_um, wavelength_um, launch_um, density_at_launch, slope_per_um, incident, *, max_lost_power=1e-6
):
    """Propagate a transverse complex aperture by forward WKB on a linear ramp.

    The input is a periodic 1D vector of vacuum-equivalent flux amplitudes.
    Each angular component is normalized to its x flux. Returns in-plane E
    (x,y,2), cBz (x,y) and fractional spectral power discarded. Real(Ey*cBz*)
    gives longitudinal flux in incident units. No backward or evanescent waves.
    Use a padded transverse grid to control wraparound. TPD in the existing
    EPW solver uses only Ey, so oblique TPD coupling is approximate.
    """
    x = np.asarray(x_um, dtype=float)
    incident = np.asarray(incident, dtype=complex)
    if x.ndim != 1 or not x.size or incident.ndim != 1 or not incident.size:
        raise ValueError("Expected nonempty 1D coordinates and incident field")
    if not np.isfinite(incident).all() or not np.any(incident):
        raise ValueError("Incident flux must be finite and nonzero")
    if not (dy_um > 0 and wavelength_um > 0 and 0 <= max_lost_power < 1):
        raise ValueError("Invalid spacing, wavelength or loss tolerance")
    distance = x[:, None] - launch_um
    n = density_at_launch + slope_per_um * distance
    if not (0 <= density_at_launch < 1 and np.all((n >= 0) & (n < 1))):
        raise ValueError("The background must be underdense from launch")
    q = wavelength_um * np.fft.fftfreq(len(incident), dy_um)
    spectrum = np.fft.fft(incident)
    blocked = q * q >= 1 - max(density_at_launch, n.max())
    power = abs(spectrum) ** 2
    loss = power[blocked].sum() / power.sum()
    if loss > max_lost_power:
        raise ValueError(f"Nonpropagating spectral fraction {loss} exceeds tolerance")
    spectrum[blocked] = 0
    q[blocked] = 0
    a = np.sqrt(1 - density_at_launch - q * q)
    b = np.sqrt(1 - n - q * q)
    phase = 2 * np.pi / wavelength_um * distance * (2 / 3) * (a * a + a * b + b * b) / (a + b)
    amp = spectrum * np.exp(1j * phase)
    ey = amp * np.sqrt(b / (1 - n))
    ex = -ey * q / b
    cb = amp * np.sqrt((1 - n) / b)
    return np.fft.ifft(np.stack([ex, ey], axis=-1), axis=1), np.fft.ifft(cb, axis=1), float(loss)
