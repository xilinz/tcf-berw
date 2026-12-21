"""Refine neutral Gaussian calibration roots and subtract the pole sum before rounding."""

import mpmath as mp
import numpy as np


def refine(system, cal, omega, seeds):
    """Refine resolved roots on the same oscillator branches as the input levels."""
    ctx = mp.mp.clone()
    ctx.dps = int(cal.precision)
    real = ctx.mpf
    w, mass, radius, lam = map(lambda x: real(float(x)), (omega, system.M_R, cal.R, cal.lam))
    L = system.L
    nu = real(L + 1.5)
    t = mass * w * radius**2
    z = ((1 - t) / (1 + t))**2
    if z == 0 or z == 1:
        raise ArithmeticError("Degenerate oscillator overlaps. Change the calibration range or precision.")
    weight = ctx.gamma(nu) * (1 - z)**nu / (8*t)

    def secular(e):
        a = (nu - e / w) / 2
        return 1 + lam * weight * ctx.hyp2f1(nu, a, a + 1, z) / a

    # The neutral pole residues obey a first-order recurrence.
    poles = []
    residue = (mass*w)**nu * 2**(2*L + 2) * ctx.gamma(nu) / (mass * ctx.pi)
    for n in range(system.pole_count):
        poles.append(((2*n + nu)*w, residue))
        residue *= (n + nu) / (n + 1)

    result = np.empty((4, len(seeds)))
    for j, seed in enumerate(seeds):
        start = real(float(seed))
        branch = ctx.floor((start/w - nu) / 2)
        gap = min(abs(start - (2*i + nu)*w) for i in (branch, branch + 1))
        if not gap:
            raise ArithmeticError("Neutral calibration seed coincides with an oscillator pole.")
        # The second secant point stays in the same pole interval.
        error = f"Cannot refine neutral calibration at E={seed:g}, omega={omega:g} (fm^-1). Check R and lam."
        try:
            e = ctx.findroot(secular, (start, start + gap * ctx.sqrt(ctx.eps)), verify=False)
            if (not ctx.isfinite(e) or ctx.floor((e/w - nu)/2) != branch
                    or not abs(secular(e)) < ctx.sqrt(ctx.eps)):
                raise ArithmeticError(error)
        except (ValueError, ZeroDivisionError) as exc:
            raise ArithmeticError(error) from exc

        # Gaussian principal-value integral, continued through threshold.
        x = 2*mass*e*radius**2
        b = ctx.sqrt(ctx.pi) * ctx.hyp1f1(1, real(1.5), -x)
        for i in range(L + 1):
            b = x*b - ctx.gamma(i + real(0.5))/2
        k = -2 * ctx.exp(x) * (1/lam - b) / (ctx.pi * radius**(2*L + 1))
        u = -ctx.fsum(res / (e - pole) * (e/pole)**(system.mu + 1) for pole, res in poles)
        result[:, j] = e, u, k, k - u
    if not np.isfinite(result).all() or np.any(np.diff(result[0]) <= 0):
        raise ArithmeticError("Nonfinite or unresolved neutral calibration levels after refinement.")
    return tuple(result)
