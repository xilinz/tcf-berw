"""Trapped levels of the separable calibration from its Green's-function quantisation condition.

Select this solver explicitly at any range with solver="green". The automatic choice
uses it below 0.5 fm. At very small ranges a Lagrange mesh
spanning the trap cannot resolve the form factor at the 1e-10 level (a 0.025 fm form factor in a 100 fm box needs
N_mesh ~ 1000 in the s wave and > 4000 in the p wave).

H = T + V_bg + lam |g><g|,  V_bg = trap + point Coulomb + centrifugal,  g = N_L r^{L+1} exp(-r^2 / 2R^2).
Levels are the roots of F(E) = 1 + lam <g| (H_bg - E)^{-1} |g>.  Between consecutive background poles F is
monotonic, so each interval holds exactly one root.  phi = (H_bg - E)^{-1} g = p + c u, with p the regular particular
solution of phi'' = q phi - 2M g and u the regular homogeneous one, both integrated outward to r_g (beyond the form
factor); c is fixed by the decaying solution's log-derivative at r_g (integrated inward from the forbidden region).
Only regular solutions are integrated outward, so a narrow form factor (R << trap length) costs nothing extra.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def make_F(M, L, ac, omega, R, lam, rtol=1e-13, *, characteristic=False):
    """The function F(E) = 1 + lam <g| (H_bg - E)^-1 |g> (E in fm^-1) whose roots are the calibration's trapped
    levels (module docstring). With characteristic=True return the continuous numerator of F.
    M = M_R, ac = alpha_c, omega and R in natural units / fm."""
    Nl = 1.0 / np.sqrt(2.0 * M * R ** (2 * L + 5))
    b = 1.0 / np.sqrt(M * omega)
    r_g = 9.0 * R
    r0 = 1e-4 * min(R, b)
    kw = dict(method="DOP853", rtol=rtol, atol=1e-300)

    def q(r, E):
        return L * (L + 1) / (r * r) + 2.0 * M * (0.5 * M * omega ** 2 * r * r + ac / r - E)

    def g(r):
        return Nl * r ** (L + 1) * np.exp(-r * r / (2.0 * R * R))

    def start(E):
        a = np.zeros(10); a[0] = 1.0                      # Frobenius series of the regular solution
        for k in range(1, 10):
            s = 2.0 * M * ac * a[k - 1] - (2.0 * M * E * a[k - 2] if k >= 2 else 0.0) + (M * M * omega ** 2 * a[k - 4] if k >= 4 else 0.0)
            a[k] = s / (k * (2 * L + 1 + k))
        kk = np.arange(10)
        u = np.sum(a * r0 ** (L + 1 + kk)); du = np.sum(a * (L + 1 + kk) * r0 ** (L + kk))
        cp = -2.0 * M * Nl / (4 * L + 6)                   # particular solution, leading term
        p = cp * r0 ** (L + 3); dp = cp * (L + 3) * r0 ** (L + 2)
        return [u, du, p, dp, Nl * r0 ** (2 * L + 3) / (2 * L + 3), cp * Nl * r0 ** (2 * L + 5) / (2 * L + 5)]

    def F(E):
        with np.errstate(over="ignore", invalid="ignore"):   # scipy's first-step estimate overflows at atol = 1e-300
            return _F(E)

    def _F(E):
        def rhs(r, y):
            qq = q(r, E); gg = g(r)
            return [y[1], qq * y[0], y[3], qq * y[2] - 2.0 * M * gg, gg * y[0], gg * y[2]]
        inner = solve_ivp(rhs, (r0, r_g), start(E), **kw)
        if not inner.success:
            raise ArithmeticError(f"Calibration integration failed at E={E:g} fm^-1: {inner.message}")
        y = inner.y[:, -1]
        r_tp = np.sqrt(max(2.0 * E / (M * omega ** 2), 0.0))
        r_big = max(r_tp, r_g) + 12.0 * b
        kap = np.sqrt(max(2.0 * M * (0.5 * M * omega ** 2 * r_big ** 2 - E), 1e-30))
        outer = solve_ivp(lambda r, z: [z[1], q(r, E) * z[0]], (r_big, r_g), [1e-200, -kap * 1e-200], **kw)
        if not outer.success:
            raise ArithmeticError(f"Decaying solution failed at E={E:g} fm^-1: {outer.message}")
        yd = outer.y[:, -1]
        # Work with the Wronskian directly. The logarithmic derivative has
        # spurious singularities at nodes of the exterior solution.
        yd = yd / np.max(np.abs(yd))
        den = y[1] * yd[0] - y[0] * yd[1]
        num = yd[1] * y[2] - yd[0] * y[3]
        if characteristic:
            return den * (1.0 + lam * y[5]) + lam * num * y[4]
        return 1.0 + lam * (y[5] + num / den * y[4])
    return F


def levels(M, L, ac, omega, R, lam, poles, E_max, rtol=1e-13, *, lowest_only=False):
    """Solve the continuous characteristic equation in each interlacing interval.

    For positive background poles the first interval below the lowest pole
    contributes only for attraction. The final interval may end at E_max.
    With lowest_only=True stop at the first level (used for matching).
    """
    from .Constants import hbarc as HB
    P = np.asarray(poles, float)
    info = f"R={R:g} fm, L={L}, lam={lam:g}, omega={omega*HB:g} MeV"
    if not lam or not np.isfinite(lam):
        raise ValueError("A finite, nonzero calibration strength is required.")
    if P.ndim != 1 or len(P) < 2 or not np.all(np.isfinite(P)) or np.any(np.diff(P) <= 0) or P[0] <= 0:
        raise ValueError(f"Expected increasing, positive background poles ({info}).")
    if not lowest_only and P[-1] < E_max:
        raise ValueError(f"Background poles do not span the calibration window ({info}). Increase pole_count.")
    H = make_F(M, L, ac, omega, R, lam, rtol, characteristic=True)
    def unresolved(e):
        raise ArithmeticError(f"Cannot resolve a calibration level near the background pole at "
                              f"{e*HB:.12g} MeV ({info}). Check the pole accuracy, increase R or change lam.")
    def check(e, sign):
        # At the first pole the numerator has the sign of lam. It alternates
        # at successive poles because the background Wronskian changes sign.
        h = H(e)
        if not np.isfinite(h) or sign * h <= 0:
            unresolved(e)
        return h

    out = []
    sign = np.sign(lam)
    if lam < 0:
        lo = 0.
        while H(lo) < 0:
            lo = -P[0] if lo == 0 else 2 * lo
            if lo < -1e3:
                raise ArithmeticError(f"Cannot bracket the negative calibration level ({info}).")
        hi = min(P[0], E_max)
        if hi == P[0]:
            check(hi, sign)
        elif H(hi) >= 0:
            return np.array([])
        e = brentq(H, lo, hi, xtol=1e-16, rtol=rtol)
        if P[0] - e <= max(1e-16, rtol * P[0]):
            unresolved(P[0])
        out.append(e)
        if lowest_only:
            return np.array(out)

    for i, (lo, pole) in enumerate(zip(P[:-1], P[1:])):
        if lo >= E_max:
            break
        if i == 0 and lam > 0:
            check(lo, sign)
        hi = min(pole, E_max)
        if hi == pole:
            check(hi, -sign)
        elif sign * H(hi) >= 0:
            break
        e = brentq(H, lo, hi, xtol=1e-16, rtol=rtol)
        nearest = min((lo, pole), key=lambda x: abs(x-e))
        if abs(nearest-e) <= max(1e-16, rtol * nearest):
            unresolved(nearest)
        if e < E_max:
            out.append(e)
        if lowest_only:
            break
        sign = -sign
    return np.asarray(out)
