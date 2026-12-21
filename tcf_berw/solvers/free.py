"""Exact free-space K(E): neutral k^(2L+1) cot(delta); charged the Coulomb-modified K_C (same convention as the
extraction).  One method for local and nonlocal potentials: radial integration with the phase shift from the
integral identity tan(delta) = B / A, B = 2 mu int F V_sr u dr / W (no cancellation at small phase shifts), matched
just outside the potential.  Local: u and the regular point-Coulomb solution integrated together.  Nonlocal
(Perey-Buck, any kernel, tabulated): Nystrom solution of the integro-differential equation.  Separable: adaptive Green function integration."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import erfc, spherical_jn, spherical_yn

from ..core.Constants import alpha_EM, hbarc as HB
from ..core.coulomb_forms import v_coulomb, point_like, coulomb_tail_check, erf_width
from ..core.coulomb_funcs import mycoulfg_mix
from ..core.nonlocal_potential import nystrom_free_space_K, pb_kernel_nat
from ..core.separable_free_K import FreeSpaceSolver
from ..core.separable import SeparableInteraction
from ..kfunc import K_from_tan_delta
from .interactions import Local, Nonlocal, PereyBuck, Separable


def _coulomb_difference(r, alpha, inter, vc=None):
    """Finite-charge field minus the point-Coulomb field in natural units."""
    if not alpha or inter.coulomb == "point":
        return 0.0
    point = alpha / r
    if inter.coulomb == "erf":
        return -point * erfc(r / erf_width(inter.R_coul))
    if vc is None:
        vc = v_coulomb(r, alpha, inter.coulomb, inter.R_coul)
    difference = vc - point
    return np.where(np.abs(difference) <= 8e-16 * np.abs(point), 0.0, difference)


def _range_fm(inter: Local, L=0, r_cap=80.0, *, alpha=0.0, threshold=1e-16, quiet=False):
    """Match past the nuclear and finite-charge tails, each weighted by r^(2L+2)."""
    r = np.linspace(0.01, r_cap, max(8000, min(1000000, int(100*r_cap))))
    weight = r ** (2 * L + 2)
    nuclear = np.abs(np.asarray(inter.V(r), float)) * weight
    coulomb = np.abs(_coulomb_difference(r, alpha, inter)) * weight
    nuclear_tail = nuclear > threshold * nuclear.max()
    coulomb_tail = coulomb > threshold * coulomb.max()
    if nuclear_tail[-1] and not quiet:
        from ..alerts import warn
        warn(f"Nuclear tail is unresolved at the {r_cap:g} fm matching limit. "
             "Check the free-space reference at a larger radius.")
    if coulomb_tail[-1] and not quiet:
        from ..alerts import warn
        warn(f"finite-charge correction is unresolved at the {r_cap:g} fm matching limit")
    active = r[nuclear_tail | coulomb_tail]
    return float(min(r_cap, (active[-1] if active.size else 1.0) + 2.0))


def _local_K(inter: Local, M_R, L, alpha, E, r_match=None, rtol=3e-14, atol=1e-300, r0=1e-5):
    """Free-space K of a local potential from the integral identity (no cancellation at small phase shifts).

    Integrated together from r0 to a (just outside the potential): the scattering solution u (full interaction), the
    regular point-Coulomb (Riccati-Bessel) solution f, and I = 2 mu int f V_sr u dr with V_sr = V + (V_C - alpha/r).
    With f = c F:  tan(delta) = B / A,  B = I / (c W),  A = (u G' - u' G) / W,  W = F G' - F' G.
    Both solutions start with their Frobenius series r^(L+1) (1 + a1 r): a1 = mu alpha / (L + 1) for point Coulomb,
    0 for a finite charge distribution (a 3e-6 effect at r0 = 1e-5 fm if omitted)."""
    from ..core.nonlocal_potential import _coulomb_FG
    a = _range_fm(inter, L, alpha=alpha) if r_match is None else float(r_match)
    k = np.sqrt(2.0 * M_R * E); eta = M_R * alpha / k if alpha else 0.0
    a_u = M_R * alpha / (L + 1) if point_like(inter.coulomb, alpha) else 0.0
    a_f = M_R * alpha / (L + 1) if alpha else 0.0

    def rhs(r, y):
        vn = float(inter.V(r)) / HB
        vc = float(v_coulomb(np.array([r]), alpha, inter.coulomb, inter.R_coul)[0]) if alpha else 0.0
        vp = alpha / r
        cu = L * (L + 1) / r ** 2 + 2.0 * M_R * (vn + vc - E); cf = L * (L + 1) / r ** 2 + 2.0 * M_R * (vp - E)
        vsr = vn + _coulomb_difference(r, alpha, inter, vc)
        return (y[1], cu * y[0], y[3], cf * y[2], 2.0 * M_R * y[2] * vsr * y[0])
    st = lambda a1: (r0 ** (L + 1) * (1.0 + a1 * r0), r0 ** L * ((L + 1) + (L + 2) * a1 * r0))
    # For an extended charge, f*u ~ r^(2L+2) and V_sr ~ -alpha/r.
    # The omitted integral is O(r0^4) or smaller for L >= 1. For L = 0
    # include both the singular and the regular part through order r0^3.
    I0 = 0.0
    if L == 0 and alpha and a_u == 0.0:
        regular = float(inter.V(r0)) / HB + float(v_coulomb(
            np.array([r0]), alpha, inter.coulomb, inter.R_coul)[0])
        I0 = 2 * M_R * r0**2 * (-alpha / 2 + r0 * (regular - alpha * a_f) / 3)
    y0 = np.array([*st(a_u), *st(a_f), I0])
    with np.errstate(over="ignore", invalid="ignore"):     # scipy's first-step estimate overflows at atol = 1e-300
        sol = solve_ivp(rhs, (r0, a), y0, method="DOP853", rtol=rtol, atol=atol)
    if not sol.success: raise RuntimeError(sol.message)
    u, up, fv, fp, I = sol.y[:, -1]
    F, Fp, G, Gp = _coulomb_FG(L, eta, k * a); Fp *= k; Gp *= k
    W = F * Gp - Fp * G
    c = (fv * Gp - fp * G) / W
    return K_from_tan_delta(L, M_R, alpha, k, float((I / (c * W)) / ((u * Gp - up * G) / W)))


def _relative_change(a, b):
    scale = np.maximum(np.abs(a), np.abs(b))
    return float(np.max(np.abs(a - b) / np.maximum(scale, np.finfo(float).tiny)))


def _checked_free(inter, system, E, ac, tol, max_steps, max_nodes):
    """Increase the domain and refine the quadrature independently."""
    L = system.L
    if not 0 < tol < 1 or type(max_steps) is not int or max_steps < 1:
        raise ValueError("Require 0 < tol < 1 and a positive integer max_steps")
    if type(max_nodes) is not int or max_nodes < 12:
        raise ValueError("max_nodes must be an integer of at least 12")
    if E.ndim != 1 or not len(E) or not np.all(np.isfinite(E) & (E > 0)):
        raise ValueError("Supply positive finite energies in MeV")
    if isinstance(inter, Separable):
        fs = FreeSpaceSolver(SeparableInteraction(M_R=system.M_R, alpha_c=ac, omega=0.0, l_ang=L, R_range=inter.R))
        values, reports = zip(*(fs.converged_K(float(e), inter.lam, tol=tol, max_steps=max_steps) for e in E))
        return np.array(values), dict(energies=list(reports))
    if isinstance(inter, Local):
        def solve(radius):
            return np.array([_local_K(inter, system.M_R, L, ac, e, r_match=radius) for e in E])
        for i in range(max_steps):
            cap = 80. * 2 ** i
            r = _range_fm(inter, L, cap, alpha=ac, threshold=min(tol ** 2, 1e-16), quiet=True)
            if r >= cap:
                continue
            outer = 1.25 * r
            a, b = solve(r), solve(outer)
            err = _relative_change(a, b)
            if err <= tol:
                return b, dict(radius_fm=outer, radius_change=err, steps=i + 1)
            # The tail is resolved. Test a genuinely larger pair of matching radii.
            for j in range(i + 1, max_steps):
                outer *= 1.25
                a, b = b, solve(outer)
                err = _relative_change(a, b)
                if err <= tol:
                    return b, dict(radius_fm=outer, radius_change=err, steps=j + 1)
            break
        raise ArithmeticError(f"Local matching radius did not converge at tol={tol:g} in {max_steps} steps")
    if isinstance(inter, PereyBuck):
        if min(inter.a, inter.beta, inter.R) <= 0:
            raise ValueError("Perey-Buck lengths must be positive")
        kernel = pb_kernel_nat(L, V0=inter.V0, R_ws=inter.R, a_ws=inter.a, beta=inter.beta)
        radius = max(20., float(np.ceil(inter.R - inter.a * np.log(tol) + inter.beta)))
        width = min(1., 2.5 * inter.beta, 2. * inter.a)
        grow = True
    elif isinstance(inter, Nonlocal):
        kernel = lambda r, rp: np.asarray(inter.kernel(r, rp), float) / HB
        radius, width, grow = float(inter.r_max), 0.5, False
    else:
        raise TypeError(f"unknown interaction {inter!r}")

    def solve(r, h):
        nodes = 12 * int(np.ceil(r / h))
        if nodes > max_nodes:
            raise ArithmeticError(f"Nonlocal refinement needs {nodes} nodes (max_nodes={max_nodes}). "
                                  "Check the length scales or raise the memory limit.")
        return nystrom_free_space_K(system.M_R, L, E, kernel, Z1Z2=system.Z1Z2, R_coul=inter.R_coul,
                                     coulomb_form=inter.coulomb, r_max=r, panel=h, n_per=12, r_match=r + 4.,
                                     rtol=min(1e-12, max(3e-14, tol / 100)))[1]

    for i in range(max_steps):
        outer = float(np.ceil(1.25 * radius)) if grow else radius
        fine = width / 2.
        value = solve(outer, fine)
        panel_error = _relative_change(value, solve(outer, width))
        radius_error = _relative_change(value, solve(radius, fine)) if grow else None
        mesh_ok = panel_error <= tol
        domain_ok = not grow or radius_error <= tol
        if mesh_ok and domain_ok:
            return value, dict(radius_fm=outer, panel_fm=fine, radius_change=radius_error,
                               panel_change=panel_error, steps=i + 1)
        if not mesh_ok:
            width = fine
        if not domain_ok:
            radius = outer
    raise ArithmeticError(f"Nonlocal reference did not converge at tol={tol:g} after {max_steps} steps "
                          f"(panel change {panel_error}, radius change {radius_error})")


def free_K(inter, system, E_MeV, *, tol=None, max_steps=5, max_nodes=2048, return_info=False):
    """Exact free-space K of interaction `inter` at energies E_MeV (MeV, > 0), in fm^-(2L+1) -- the quantity fit()
    extracts (neutral k^(2L+1) cot(delta), charged the Coulomb-modified K).  Local and nonlocal interactions: radial
    integration with the phase shift from the integral identity (module docstring); Separable: adaptive Green function integration.

    Specify tol to check relative changes in K across all requested energies as the local
    matching radius or nonlocal quadrature is refined. Perey-Buck also tests a larger
    domain. A supplied Nonlocal kernel has fixed support. Separable uses its own
    range-scaled convergence metric. max_steps limits refinements and max_nodes limits
    the nonlocal grid. Failure raises ArithmeticError. With tol specified, return_info=True
    returns (K, diagnostics). With tol=None, use the standard reference settings.
    """
    E = np.atleast_1d(np.asarray(E_MeV, float)) / HB; L = system.L; ac = float(system.Z1Z2) * alpha_EM
    if hasattr(inter, "coulomb"): coulomb_tail_check(inter.coulomb, ac)
    if tol is not None:
        values, info = _checked_free(inter, system, E, ac, tol, max_steps, max_nodes)
        return (values, info) if return_info else values
    if return_info:
        raise ValueError("Specify tol to obtain convergence diagnostics")
    if isinstance(inter, Local):
        radius = _range_fm(inter, L, alpha=ac)
        return np.array([_local_K(inter, system.M_R, L, ac, e, r_match=radius) for e in E])
    if isinstance(inter, PereyBuck):
        if (inter.R, inter.a, inter.beta) != (1.5, 0.5, 0.85):
            from ..alerts import warn
            warn("The Perey-Buck reference uses a 20 fm domain and 1 fm panels. "
                 "Specify tol to check a larger domain and finer panels for these ranges.")
        kern = pb_kernel_nat(L, V0=inter.V0, R_ws=inter.R, a_ws=inter.a, beta=inter.beta)
        return np.asarray(nystrom_free_space_K(system.M_R, L, E, kern, Z1Z2=system.Z1Z2, R_coul=inter.R_coul,
                                               coulomb_form=inter.coulomb, r_max=20.0, panel=1.0, n_per=12, r_match=24.0)[1], float)
    if isinstance(inter, Nonlocal):
        kern = lambda r, rp: np.asarray(inter.kernel(r, rp), float) / HB
        return np.asarray(nystrom_free_space_K(system.M_R, L, E, kern, Z1Z2=system.Z1Z2, R_coul=inter.R_coul,
                                               coulomb_form=inter.coulomb, r_max=float(np.ceil(inter.r_max)), panel=0.5,
                                               n_per=12, r_match=float(np.ceil(inter.r_max)) + 4.0)[1], float)
    if isinstance(inter, Separable):
        fs = FreeSpaceSolver(SeparableInteraction(M_R=system.M_R, alpha_c=ac, omega=0.0, l_ang=L, R_range=inter.R))
        return np.array([fs.extract_effective_range_function(float(e), inter.lam) for e in E])
    raise TypeError(f"unknown interaction {inter!r}")
