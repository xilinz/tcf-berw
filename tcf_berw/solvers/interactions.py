"""Model interactions for generating test data (MeV, fm) -- not used by tcf_berw.fit.

The Coulomb force is set by System.Z1Z2; its short-range form belongs to the interaction:
'erf' (Gaussian charge with the rms radius of a uniform sphere of radius R_coul; smooth), 'point', or your own
function V_C(r) in MeV -- the full Coulomb potential of the system, reaching Z1Z2 alpha hbarc / r at large r -- for
local and nonlocal interactions alike.  Give V (or the kernel) as the strong interaction alone: the Coulomb term is
added by the solvers (the same V_C on the Lagrange-mesh diagonal for the levels; matched to point-Coulomb functions,
with V_C - alpha/r as short-range, for K), and 'point' is exact without any short-distance regularisation.
Smooth forms only: a uniformly charged sphere is not built in and limits the accuracy (see Local)."""
from __future__ import annotations

import dataclasses as dc
from typing import Callable

import numpy as np

from ..alerts import warn


@dc.dataclass(frozen=True)
class Local:
    """Local potential V(r) [MeV] (r in fm; V called with arrays).

    Coulomb (added from system.Z1Z2): coulomb="erf" (Gaussian charge, rms radius of a uniform sphere of radius R_coul
    in fm; default), "point", or your own function V_C(r) -> MeV (r in fm, called with arrays), the full Coulomb
    potential of the system, e.g. for a sum-of-Gaussians charge density (weights w_k summing to 1, widths b_k in fm)
        e2 = tb.solvers.E2_MEV_FM          # alpha_EM hbar c as used by the package (1.4399645 MeV fm)
        V_C = lambda r: Z1Z2 * e2 * (0.6 * erf(r / 0.9) + 0.4 * erf(r / 1.6)) / r      # scipy.special.erf
    It must reach Z1Z2 e2 / r at large r to 1e-8 (checked at 20 fm, warned about otherwise: a rounded e2 such as 1.44
    is a different potential at the precision of the benchmarks); R_coul is then unused.
    Use a smooth potential. Supplying the potential of a uniformly charged sphere as V_C reduces accuracy.
    Its second derivative jumps at the radius R_c, so (i) the trapped levels converge only as N^-3 in the mesh size,
    to ~2e-8 at the mesh cap for omega ~ 1 MeV (rtol=1e-10 raises a convergence error, but rtol=1e-7 is attainable), and
    (ii) the exact nonlocal K (Nystrom on fixed 0.5 fm panels) has an error of ~1e-7 unless R_c is a multiple of 0.5 fm
    (the local K, integrated adaptively, is unaffected).  "erf" at the same rms radius, or a sum of Gaussians as
    above, converges to 1e-10."""
    V: Callable
    coulomb: object = "erf"           # "erf" (R_coul), "point", or V_C(r) in MeV (the full Coulomb potential)
    R_coul: float = 1.5
    name: str = "local"


def WoodsSaxon(V0=60.0, R=1.5, a=0.5, coulomb="erf", R_coul=1.5):
    """Local Woods-Saxon V(r) = -V0 / (1 + exp((r - R) / a)): V0 in MeV, R and a in fm (a Local; coulomb as there)."""
    return Local(lambda r: -V0 / (1.0 + np.exp((np.asarray(r) - R) / a)), coulomb, R_coul, f"WS(V0={V0},R={R},a={a})")


def Gaussian(V0=65.0, R_G=1.5, coulomb="erf", R_coul=1.5):
    """Local Gaussian V(r) = -V0 exp(-(r / R_G)^2): V0 in MeV, R_G in fm (a Local; coulomb as there)."""
    return Local(lambda r: -V0 * np.exp(-(np.asarray(r) / R_G) ** 2), coulomb, R_coul, f"Gauss(V0={V0},R_G={R_G})")


def potential_mesh(N, r_max):
    """The recommended table nodes: N Gauss-Legendre points on [0, r_max] fm (the Lagrange-mesh nodes of that interval).

    A potential tabulated here is interpolated by the polynomial through the nodes, which converges spectrally for a
    smooth potential (Woods-Saxon on [0, 20] fm: 1e-11 relative at N = 100, 1e-15 at N = 160), so the table limits
    neither the trapped levels nor the free-space K.  Choose r_max where the nuclear interaction is negligible."""
    x, _ = np.polynomial.legendre.leggauss(int(N))
    return 0.5 * float(r_max) * (x + 1.0)


def _legendre_rmax(r):
    """r_max if r are the Gauss-Legendre nodes of [0, r_max], else None."""
    x, _ = np.polynomial.legendre.leggauss(r.size)
    r_max = 2.0 * r[-1] / (x[-1] + 1.0)
    return r_max if np.allclose(r, 0.5 * r_max * (x + 1.0), rtol=1e-9, atol=1e-12 * r_max) else None


def _legendre_basis(nodes, r_max):
    """Barycentric Lagrange basis on Gauss-Legendre nodes: B(q)[m, k] = l_k(q_m), exact at the nodes."""
    x, lam = np.polynomial.legendre.leggauss(nodes.size)
    w = (-1.0) ** np.arange(nodes.size) * np.sqrt((1.0 - x ** 2) * lam)

    def B(q):
        q = np.asarray(q, float).ravel()
        d = q[:, None] - nodes[None, :]
        hit = d == 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = w[None, :] / d
            out = t / t.sum(axis=1, keepdims=True)
        rows = hit.any(axis=1)
        out[rows] = hit[rows].astype(float)
        return out
    return B


def _check_finite(v, name):
    """Tables must be finite: NaN or inf (e.g. an overflowing Bessel factor times an underflowing Gaussian) would
    otherwise make the level solver run for a very long time instead of failing."""
    bad = ~np.isfinite(v)
    if bad.any():
        raise ValueError(f"{name} has {int(bad.sum())} non-finite entries (NaN or inf) of {v.size}; for kernels with "
                         f"exp(-(r^2 + r'^2)/b^2) i_L(2 r r'/b^2) use the scaled form exp(-(r - r')^2/b^2) e^-z i_L(z)")


def _check_grid(r, name="r_fm"):
    r = np.asarray(r, float)
    if r.ndim != 1 or r.size < 6: raise ValueError(f"{name}: 1-D array with at least 6 points")
    if r[0] < 0 or np.any(np.diff(r) <= 0): raise ValueError(f"{name} must be non-negative and strictly increasing")
    return r


def Tabulated(r_fm, V_MeV, coulomb="erf", R_coul=1.5, name="tabulated local", tail_tol_MeV=1e-10):
    """Local potential given on mesh points r_fm [fm] -> V_MeV [MeV], as a Local interaction; zero beyond the table.

    Recommended: r_fm = potential_mesh(N, r_max) (Gauss-Legendre nodes, detected automatically), interpolated by the
    polynomial through the nodes -- spectral accuracy for a smooth potential.  Any other increasing grid is interpolated
    by a quintic spline, accurate to O(h^6) (a cubic spline's third-derivative jumps would stall the Lagrange-mesh
    convergence).  The table must reach r where the nuclear interaction is negligible (|V(r_max)| <= tail_tol_MeV): small phase
    shifts are sensitive to the tail (Woods-Saxon, L = 4: cutting at 14 fm, where V ~ 1e-9 MeV, changes K by 1e-5;
    at 20 fm by < 1e-9).  The exact-K command reports this sensitivity.  It holds
    the nuclear part only: the Coulomb force follows from System.Z1Z2 with the chosen short-range form ('erf' of
    radius R_coul, or 'point') or, for any other form, coulomb=V_C with V_C(r) -> MeV the full Coulomb potential
    (see Local).  Do not put the Coulomb potential into the table: its 1/r singularity interpolates poorly."""
    r = _check_grid(r_fm); v = np.asarray(V_MeV, float)
    if v.shape != r.shape: raise ValueError("V_MeV must have the shape of r_fm")
    _check_finite(v, "V_MeV")
    if abs(v[-1]) > tail_tol_MeV:
        warn(f"|V(r_max = {r[-1]:g} fm)| = {abs(v[-1]):.2e} MeV > tail_tol_MeV = {tail_tol_MeV:g}: the potential is cut "
             f"to zero there; extend the table to larger r (small high-L phase shifts are sensitive to the tail)")
    r_leg = _legendre_rmax(r)
    if r_leg is not None:
        B, r_max = _legendre_basis(r, r_leg), r_leg
        f = lambda x: (B(x) @ v).reshape(np.shape(x))
    else:
        from scipy.interpolate import make_interp_spline
        f, r_max = make_interp_spline(r, v, k=5), float(r[-1])

    def V(x):
        x = np.asarray(x, float)
        return np.where(x <= r_max, f(np.minimum(x, r_max)), 0.0)
    return Local(V, coulomb, R_coul, name + (" (Gauss-Legendre table)" if r_leg is not None else " (spline)"))


@dc.dataclass(frozen=True)
class Nonlocal:
    """Nonlocal potential in one partial wave: the radial kernel V_L(r, r') [MeV/fm] (r, r' in fm; broadcasts),
    acting as (V u)(r) = int_0^r_max V_L(r, r') u(r') dr', and zero for r or r' > r_max.  The same kernel feeds the
    trapped levels (Lagrange mesh) and the exact free-space K (Nystrom).

    Coulomb (added from system.Z1Z2): coulomb="erf" (Gaussian charge, rms radius of a uniform sphere of radius R_coul
    in fm; default), "point", or your own function V_C(r) -> MeV (r in fm, called with arrays), the full Coulomb
    potential of the system, e.g. for a sum-of-Gaussians charge density (weights w_k summing to 1, widths b_k in fm)
        e2 = tb.solvers.E2_MEV_FM          # alpha_EM hbar c as used by the package (1.4399645 MeV fm)
        V_C = lambda r: Z1Z2 * e2 * (0.6 * erf(r / 0.9) + 0.4 * erf(r / 1.6)) / r      # scipy.special.erf
    It must reach Z1Z2 e2 / r at large r to 1e-8 (checked at 20 fm, warned about otherwise: a rounded e2 such as 1.44
    is a different potential at the precision of the benchmarks); R_coul is then unused.
    Use a smooth potential. Supplying the potential of a uniformly charged sphere as V_C reduces accuracy.
    Its second derivative jumps at the radius R_c, so (i) the trapped levels converge only as N^-3 in the mesh size,
    to ~2e-8 at the mesh cap for omega ~ 1 MeV (rtol=1e-10 raises a convergence error, but rtol=1e-7 is attainable), and
    (ii) the exact nonlocal K (Nystrom on fixed 0.5 fm panels) has an error of ~1e-7 unless R_c is a multiple of 0.5 fm
    (the local K, integrated adaptively, is unaffected).  "erf" at the same rms radius, or a sum of Gaussians as
    above, converges to 1e-10."""
    kernel: Callable
    r_max: float
    coulomb: object = "erf"           # "erf" (R_coul), "point", or V_C(r) in MeV (the full Coulomb potential)
    R_coul: float = 1.5
    name: str = "nonlocal"


R_THR = 1.0          # fm: range of the threshold factor s(r) = r / (r + R_THR) used for kernels vanishing at r = 0


def _vanishes_at_origin(r, v):
    """True if the kernel table falls off towards r = r' = 0 (power > 1/2 along the diagonal at the first nodes)."""
    d = np.abs(np.diag(v)); pos = r > 0
    rr, dd = r[pos][:3], d[pos][:3]
    if dd[0] == 0.0:
        return True
    if dd[-1] == 0.0:
        return False
    return np.log(dd[-1] / dd[0]) / (2.0 * np.log(rr[-1] / rr[0])) > 0.5


def TabulatedNonlocal(r_fm, V_MeV_per_fm, coulomb="erf", R_coul=1.5, name="tabulated nonlocal", tail_tol=1e-10):
    """Nonlocal kernel given on a grid: V_MeV_per_fm[i, j] = V_L(r_i, r_j) [MeV/fm] for the partial wave of the System.

    Recommended: r_fm = potential_mesh(N, r_max) (detected automatically), interpolated by the tensor-product
    polynomial through the nodes -- spectral accuracy (Perey-Buck on [0, 14] fm: 4e-13 relative at N = 80).  Any other
    increasing grid uses a bivariate quintic spline.  The table is symmetrised (a Hermitian potential has
    V_L(r, r') = V_L(r', r); both interpolants preserve the symmetry) and the kernel is zero outside [0, r_max]; the
    last row and column must be negligible: max |V| there <= tail_tol * max |V| (see Tabulated on tail sensitivity).
    Free-space K: Nystrom solution with the phase shift from the integral identity (as for Perey-Buck); trapped
    levels: the package's Lagrange-mesh solver with the interpolated kernel.

    Any behaviour at the origin is handled: kernels vanishing there (like (r r')^(L+1) for a smooth 3D potential,
    e.g. Perey-Buck, or (r r')^L for L >= 1) are interpolated as V / (s(r) s(r')) with s = r / (r + 1 fm), kernels
    finite at the origin (e.g. (r r')^L at L = 0) directly; both reproduce levels and K to ~1e-12 for L = 0-4
    (tests/test_tabulated.py).  Accuracy requires (i) a smooth kernel -- a cusp at
    r = r' or a kink limits the Lagrange mesh itself (1e-3 for exp(-|r - r'|/0.5 fm)); (ii) enough nodes for its
    narrowest structure -- 100 nodes on 14 fm resolve Perey-Buck with beta = 0.85 fm to 5e-12 but beta = 0.2 fm only
    to 4e-6 (N should grow like 1/beta); (iii) a kernel negligible at r_max (tail_tol).
    Coulomb: coulomb="erf" / "point" / a function V_C(r) -> MeV, as for Local; it is added as a local term."""
    r = _check_grid(r_fm); v = np.asarray(V_MeV_per_fm, float)
    if v.shape != (r.size, r.size): raise ValueError("V_MeV_per_fm must be a square array matching r_fm")
    _check_finite(v, "V_MeV_per_fm")
    vmax = np.max(np.abs(v))
    if not np.allclose(v, v.T, rtol=1e-8, atol=1e-12 * vmax):
        warn(f"kernel table is not symmetric in (r, r') (max asymmetry {np.max(np.abs(v - v.T)) / vmax:.1e} of max |V|): "
             f"it is symmetrised, as a Hermitian potential requires")
    edge = max(np.max(np.abs(v[-1, :])), np.max(np.abs(v[:, -1])))
    if edge > tail_tol * vmax:
        warn(f"kernel at r_max = {r[-1]:g} fm is {edge / vmax:.1e} of its maximum (> tail_tol = {tail_tol:g}): it is cut "
             f"to zero beyond; extend the grid")
    v = 0.5 * (v + v.T)
    # Interpolated quantity.  A kernel that vanishes at the origin (every kernel of a smooth 3D potential, ~ (r r')^(L+1))
    # is divided by the threshold factor s(r) s(r'), s = r / (r + R_THR): the interpolant then vanishes exactly at the
    # origin, where interpolating V itself leaves rounding noise that matters at high L and low E (6e-11 in K at L = 4,
    # 2 MeV), while s -> 1 far out, so the noise is not amplified where the kernel is ~0 (dividing by r r' instead
    # makes the free-space ODE resolve that amplified noise step by step).  A kernel finite at the origin (e.g.
    # (r r')^L at L = 0) is interpolated directly.  Measured: <= 1e-12 in levels and K for both kinds, L = 0-4.
    vanishing = _vanishes_at_origin(r, v)
    if vanishing:
        if r[0] == 0.0:                               # s(0) = 0: the r = 0 row and column carry no information
            r, v = r[1:], v[1:, 1:]
        sr = r / (r + R_THR); v = v / np.outer(sr, sr)
    thr = (lambda z: z / (z + R_THR)) if vanishing else (lambda z: 1.0)
    r_leg = _legendre_rmax(r)
    if r_leg is not None:
        B, r_max = _legendre_basis(r, r_leg), r_leg

        cache = {}                                      # V B(y)^T for a recurring y set (the Nystrom nodes)

        def ev(x, y):                                   # outer-product structure: B(x) V B(y)^T on the unique points
            ux, ix = np.unique(x, return_inverse=True); uy, iy = np.unique(y, return_inverse=True)
            key = uy.tobytes()
            if key not in cache:
                if len(cache) > 8: cache.clear()
                cache[key] = v @ B(uy).T
            return (B(ux) @ cache[key])[ix, iy]
    else:
        from scipy.interpolate import RectBivariateSpline
        sp, r_max = RectBivariateSpline(r, r, v, kx=5, ky=5), float(r[-1])
        ev = lambda x, y: sp.ev(x, y)

    def kernel(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        xc, yc = np.minimum(x, r_max), np.minimum(y, r_max)
        val = thr(xc) * thr(yc) * ev(xc.ravel(), yc.ravel()).reshape(x.shape)
        return np.where((x <= r_max) & (y <= r_max), val, 0.0)
    return Nonlocal(kernel, r_max, coulomb, R_coul, name + (" (Gauss-Legendre table)" if r_leg is not None else " (spline)"))


@dc.dataclass(frozen=True)
class PereyBuck:
    """Perey-Buck nonlocal Woods-Saxon: V(r, r') = U_WS((r + r')/2) exp(-|r - r'|^2 / beta^2) / (pi^1.5 beta^3).

    Coulomb (added from system.Z1Z2): coulomb="erf" (Gaussian charge, rms radius of a uniform sphere of radius R_coul
    in fm; default), "point", or your own function V_C(r) -> MeV (r in fm, called with arrays), the full Coulomb
    potential of the system, e.g. for a sum-of-Gaussians charge density (weights w_k summing to 1, widths b_k in fm)
        e2 = tb.solvers.E2_MEV_FM          # alpha_EM hbar c as used by the package (1.4399645 MeV fm)
        V_C = lambda r: Z1Z2 * e2 * (0.6 * erf(r / 0.9) + 0.4 * erf(r / 1.6)) / r      # scipy.special.erf
    It must reach Z1Z2 e2 / r at large r to 1e-8 (checked at 20 fm, warned about otherwise: a rounded e2 such as 1.44
    is a different potential at the precision of the benchmarks); R_coul is then unused.
    Use a smooth potential. Supplying the potential of a uniformly charged sphere as V_C reduces accuracy.
    Its second derivative jumps at the radius R_c, so (i) the trapped levels converge only as N^-3 in the mesh size,
    to ~2e-8 at the mesh cap for omega ~ 1 MeV (rtol=1e-10 raises a convergence error, but rtol=1e-7 is attainable), and
    (ii) the exact nonlocal K (Nystrom on fixed 0.5 fm panels) has an error of ~1e-7 unless R_c is a multiple of 0.5 fm
    (the local K, integrated adaptively, is unaffected).  "erf" at the same rms radius, or a sum of Gaussians as
    above, converges to 1e-10."""
    V0: float = 71.0
    R: float = 1.5
    a: float = 0.5
    beta: float = 0.85
    coulomb: object = "erf"           # "erf" (R_coul), "point", or V_C(r) in MeV (the full Coulomb potential)
    R_coul: float = 1.5


@dc.dataclass(frozen=True)
class Separable:
    """Separable Gaussian form factor of range R and strength lam, point Coulomb: the calibration interaction."""
    R: float = 1.0
    lam: float = 1.0
