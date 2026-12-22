"""Check periodic flux covariance FWHM using the full launch and unbiased x lags."""

import numpy as np


def width(c, step=0.125):
    hits = np.flatnonzero(c < 0.5)
    if not hits.size:
        return np.nan
    i = hits[0]
    return step * (i - 1 + (c[i - 1] - 0.5) / (c[i - 1] - c[i])) * 2


def check(flux):
    a = flux - 1
    cy = np.fft.irfft(np.mean(abs(np.fft.rfft(a, axis=1)) ** 2, axis=0))
    n = len(a)
    cx = np.fft.irfft(np.mean(abs(np.fft.rfft(a, n=2 * n, axis=0)) ** 2, axis=1))[:n] / np.arange(n, 0, -1)
    return {
        "flux_error": abs(a.mean(axis=1)).max(),
        "contrast": a.std(),
        "fwhm_y": width(cy / cy[0]),
        "fwhm_x": width(cx / cx[0]),
        "p99": np.percentile(flux, 99),
        "maximum": flux.max(),
    }


if __name__ == "__main__":
    from adept._lpse2d_cpp.core.angular import planar_pump

    for ny in (1600, 8000):
        mask = abs(np.fft.fftfreq(ny, 0.125) * 0.351) <= 1 / 13.4
        phase = np.random.default_rng(187).uniform(0, 2 * np.pi, ny)
        incident = np.fft.ifft(mask * np.exp(1j * phase)) * ny / np.sqrt(mask.sum())
        e, b, _ = planar_pump((np.arange(960) + 0.5) * 0.125 - 60, 0.125, 0.351, -60, 0.205, 1 / 2400, incident)
        flux = (e[..., 1] * b.conj()).real
        print(ny, mask.sum(), check(flux))
        if ny == 8000:
            from .views import views

            views(flux, "Incident pump flux  ·  static f/6.7", "Flux  ($10^{14}$ W/cm²)", "pump.png")
