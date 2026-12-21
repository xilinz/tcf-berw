"""Short-range forms of the Coulomb potential for the application interactions, local and nonlocal alike.

All forms share the identical long-range tail alpha_c / r (to machine precision beyond a few fm), so the
Sommerfeld parameter, the Coulomb asymptotics and the point-Coulomb trap poles of U0 are unchanged; they differ
only at short distance, where the difference is part of the "strong" interaction whose K is extracted.

  'point'  : V = alpha_c / r
  'erf'    : Coulomb field of a GAUSSIAN charge density rho ~ exp(-r^2/b^2)
             V = alpha_c erf(r/b) / r,   V(0) = 2 alpha_c / (sqrt(pi) b)
             Smooth (C-infinity); reaches alpha_c/r as erfc(r/b).  b is fixed by R_coul, interpreted as the
             EQUIVALENT uniform-sphere radius (same rms charge radius):  <r^2> = 3/5 R_coul^2 = 3/2 b^2,
             i.e. b = sqrt(2/5) R_coul  (0.949 fm for R_coul = 1.5 fm).

  callable : your own Coulomb potential V_C(r) in MeV (r in fm, arrays), the FULL potential for the system's Z1Z2.
             It must reach Z1Z2 alpha hbarc / r at large r (checked by coulomb_tail_check); its short-range difference
             from point Coulomb is part of the "strong" interaction, as for 'erf'.  It should be smooth: a uniformly
             charged sphere (not built in; kink in the second derivative at R_c) limits the levels to ~2e-8 and
             the nonlocal free-space K to ~1e-7 (see tcf_berw.solvers.Local).

Units are the caller's for the named forms: pass alpha_c in natural units (fm^-1 * fm) for natural-unit potentials, or
Z1Z2 * alpha_EM * hbarc for MeV.  A callable is always in MeV and is returned in natural units (divided by hbarc).
"""
import numpy as np
from scipy.special import erf as _erf

COULOMB_FORMS = ("point", "erf")


def check_coulomb_form(coulomb_form):
    """Normalised name of a Coulomb form ("erf", "point"), or the callable itself; ValueError for an unknown one."""
    if callable(coulomb_form):
        return coulomb_form
    cf = str(coulomb_form).lower()
    if cf not in COULOMB_FORMS:
        raise ValueError(f"coulomb_form must be one of {COULOMB_FORMS}, got {coulomb_form!r}")
    return cf


def erf_width(R_coul):
    """Gaussian charge width b with the same rms radius as a uniform sphere of radius R_coul."""
    return np.sqrt(2.0 / 5.0) * float(R_coul)


def v_coulomb(r, alpha_c, coulomb_form, R_coul=None):
    """Coulomb potential (scalar or array r > 0) for the given form; alpha_c carries the units."""
    cf = check_coulomb_form(coulomb_form)
    scalar = np.ndim(r) == 0
    r = np.atleast_1d(np.asarray(r, float))
    if alpha_c == 0.0:
        out = np.zeros_like(r)
    elif callable(cf):
        from .Constants import hbarc
        out = np.asarray(cf(r), float) / hbarc
        if out.shape != r.shape:
            raise ValueError("a callable Coulomb form must return an array of the shape of r")
    elif cf == "point":
        out = alpha_c / r
    else:
        b = erf_width(R_coul); x = r / b
        small = x < 1e-4      # erf(x)/x = 2/sqrt(pi) (1 - x^2/3 + x^4/10 - ...)
        out = np.empty_like(r)
        out[~small] = alpha_c * _erf(x[~small]) / r[~small]
        out[small] = alpha_c * (2.0 / np.sqrt(np.pi)) * (1.0 - x[small] ** 2 / 3.0 + x[small] ** 4 / 10.0) / b
    return float(out[0]) if scalar else out


def point_like(coulomb_form, alpha_c, r0=1e-6):
    """True if the form behaves as alpha_c / r at the origin (point Coulomb), which adds the Frobenius term
    mu alpha_c r / (L + 1) to the regular solution; False for a finite charge distribution."""
    if alpha_c == 0.0:
        return False
    if callable(coulomb_form):
        return abs(r0 * float(v_coulomb(np.array([r0]), alpha_c, coulomb_form)[0]) / alpha_c - 1.0) < 1e-3
    return check_coulomb_form(coulomb_form) == "point"


def coulomb_tail_check(coulomb_form, alpha_c, r_far=20.0, tol=1e-8):
    """For a callable form: relative deviation from alpha_c / r at r_far (fm), warned about if above tol (the
    background U0 and the Coulomb matching assume point Coulomb there).  Named forms return 0."""
    if not callable(coulomb_form) or alpha_c == 0.0:
        return 0.0
    dev = abs(r_far * float(v_coulomb(np.array([r_far]), alpha_c, coulomb_form)[0]) / alpha_c - 1.0)
    if dev > tol:
        from ..alerts import warn
        from .Constants import alpha_EM, hbarc
        E2 = alpha_EM * hbarc
        warn(f"the Coulomb potential given as a function deviates from Z1Z2 alpha/r by {dev:.1e} (relative) at "
             f"r = {r_far:g} fm: it must reach point Coulomb there (check its Z1Z2, its units (MeV) and e^2: use "
             f"tb.solvers.E2_MEV_FM = alpha_EM hbar c = {E2:.9f} MeV fm)")
    return dev
