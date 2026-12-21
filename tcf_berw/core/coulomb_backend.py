"""Coulomb wave functions F, F', G, G' with a pure-Python fallback.

The default installation uses mpmath for the functions and numerical derivatives.
If the optional compiled coulomb_Barnett extension is available, mycoulfg uses it
instead. The compiled extension and its source are separate from this distribution.
Use coulomb_backend_name() to identify the selected implementation.

Check accuracy below the Coulomb barrier before relying on the compiled routine.
For L=4, eta=2 and rho=0.3, the regular solutions differ by about 4.5 percent.
The mpmath value is stable to 12 digits at 20, 40 and 60 decimal places.
"""
from __future__ import annotations

from mpmath import fp, mp

_H = 1e-6           # step for the differentiated derivatives, as used in coulomb_funcs
_DIR = 0

try:                                                    # pragma: no cover
    from coulomb_Barnett import mycoulfg as _barnett
    _BACKEND = "barnett"
except Exception:                                       # pragma: no cover
    _barnett = None
    _BACKEND = "mpmath"


def coulomb_backend_name() -> str:
    """'barnett' (compiled) or 'mpmath' (pure Python)."""
    return _BACKEND


def _mpmath_fg(angL, eta, rho):
    """F, F', G, G', IFAIL via mpmath; same signature as Barnett's mycoulfg."""
    f = fp.mpf(mp.coulombf(angL, eta, rho))
    g = fp.mpf(mp.coulombg(angL, eta, rho))
    df = fp.mpf(mp.diff(lambda x: mp.coulombf(angL, eta, x), rho, 1,
                        h=_H, direction=_DIR))
    dg = fp.mpf(mp.diff(lambda x: mp.coulombg(angL, eta, x), rho, 1,
                        h=_H, direction=_DIR))
    return f, df, g, dg, 0


def mycoulfg(angL, eta, rho):
    """Regular and irregular Coulomb functions and their rho-derivatives.

    Returns ``(F, dF/drho, G, dG/drho, IFAIL)``.  IFAIL is 0 on success; the mpmath
    backend always reports 0 because it raises rather than returning a failure code.
    """
    if _barnett is not None:
        return _barnett(angL, eta, rho)
    return _mpmath_fg(angL, eta, rho)
