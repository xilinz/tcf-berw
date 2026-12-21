"""Sensitivity of the calibrated response to the highest included poles."""
import numpy as np

from .background import background
from .core.Constants import hbarc as HB


def screen(system, calibration, E, omega, G, D0):
    """Remove the upper quarter of the sum on both sides at fixed degree.

    Project the removed terms directly to avoid subtracting two large responses.
    Compare the resulting shift with the pointwise calibration standard deviation.
    This tests the response before extraction, without reselecting the degree.
    """
    sd = np.sqrt(np.sum(G * G, axis=1) + D0) * system.scale
    n = system.pole_count
    keep = 3 * n // 4
    worst = 0.
    peak = 0.
    skipped = []
    for w in np.unique(omega):
        bg = background(system, w)
        idx = omega == w
        x = calibration.slices.sl[w][0]
        y = E[idx]
        top = max(np.max(np.abs(x)), np.max(np.abs(y)))
        peak = max(peak, float(top * HB))
        if top >= bg.E_n_list[keep - 1]:
            skipped.append(float(w * HB))
            continue
        poles = bg.E_n_list[keep:]
        residues = bg.residue_list[keep:]

        def tail(z):
            z = z[:, None]
            return np.sum(residues / (poles - z) * (z / poles) ** (system.mu + 1), axis=1)

        degree = calibration.fits.degree_used[w]
        model = np.polynomial.Chebyshev.fit(x, tail(x), degree) if degree else lambda z: np.mean(tail(x))
        shift = np.abs(tail(y) - model(y))
        ratio = np.max(shift / np.maximum(sd[idx], np.finfo(float).tiny))
        worst = max(worst, float(ratio))
    messages = []
    if skipped:
        messages.append(f"The {keep}-pole comparison does not span the energy range at "
                        f"{len(skipped)} frequencies starting at {min(skipped):g} MeV. Increase System.pole_count "
                        "and repeat calibration and extraction.")
    if worst > 1:
        messages.append(f"Reducing the background sum from {n} to {keep} poles changes the matched response "
                        f"by up to {worst:.3g} calibration standard deviations. Check a larger pole_count.")
    if system.alpha_c and peak > system.shoot_max_MeV:
        messages.append(f"The sampled range reaches {peak:g} MeV beyond the charged shooting limit "
                        f"of {system.shoot_max_MeV:g} MeV. Check a larger System.shoot_max_MeV.")
    return dict(pole_count=n, compared_count=keep, shoot_max_MeV=system.shoot_max_MeV,
                peak_MeV=peak, skipped_MeV=skipped, max_shift_over_sd=worst), messages
