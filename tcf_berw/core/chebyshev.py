"""Chebyshev polynomials T_n of the extraction terms (tcf_berw.protocol.fit)."""
import numpy as np


def _cheb_T(n: int, x):
    """Evaluate T_n(x) on [-1, 1] and its polynomial continuation outside the interval."""
    x = np.asarray(x, float)
    out = np.cos(n * np.arccos(np.clip(x, -1.0, 1.0)))
    big = np.abs(x) > 1.0
    if np.any(big):
        xb = x[big] if out.ndim else x
        vb = np.cosh(n * np.arccosh(np.abs(xb))) * np.where(xb < 0, (-1.0) ** n, 1.0)
        if out.ndim: out[big] = vb
        else: out = float(vb)
    return out
