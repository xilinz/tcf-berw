"""Trapped levels: Lagrange-mesh diagonalisation of H = T + V + V_C + mu omega^2 r^2 / 2, converged in mesh size and
box radius (tcf_berw.core.trapped.TrappedStateSolver)."""
from __future__ import annotations

import numpy as np

from ..core.Constants import alpha_EM, hbarc as HB
from ..core.coulomb_forms import v_coulomb, coulomb_tail_check
from ..core.nonlocal_potential import PereyBuckInteraction
from ..core.separable import SeparableInteraction
from ..core.trapped import TrappedStateSolver
from .interactions import Local, Nonlocal, PereyBuck, Separable


class _LocalTrap:
    def __init__(self, inter: Local, M_R, omega, L, alpha_c):
        self.inter, self.M_R, self.omega, self.l, self.alpha_c = inter, float(M_R), float(omega), int(L), float(alpha_c)

    def assemble_internal_hamiltonian(self, mesh, lambda_coup=1.0):
        r = np.asarray(mesh.r_ir_wo_wts, float)
        v = lambda_coup * np.asarray(self.inter.V(r), float) / HB
        if self.alpha_c: v = v + v_coulomb(r, self.alpha_c, self.inter.coulomb, self.inter.R_coul)
        v = v + 0.5 * self.M_R * self.omega ** 2 * r ** 2 + (self.l * (self.l + 1) / (2.0 * self.M_R * r ** 2) if self.l else 0.0)
        return mesh.T_kin_ir_jc + np.diag(v)


class _NonlocalTrap(_LocalTrap):
    """H = T + [trap + centrifugal + Coulomb] + V_L(r, r'): the kernel enters the Lagrange-mesh matrix as
    sqrt(a w_i) V_L(r_i, r_j) sqrt(a w_j), as for Perey-Buck."""

    def assemble_internal_hamiltonian(self, mesh, lambda_coup=1.0):
        r = np.asarray(mesh.r_ir_wo_wts, float); sw = np.sqrt(np.asarray(mesh.w_ir_wo_wts, float) * mesh.a)
        v = 0.5 * self.M_R * self.omega ** 2 * r ** 2 + (self.l * (self.l + 1) / (2.0 * self.M_R * r ** 2) if self.l else 0.0)
        if self.alpha_c: v = v + v_coulomb(r, self.alpha_c, self.inter.coulomb, self.inter.R_coul)
        Kr = np.asarray(self.inter.kernel(r[:, None], r[None, :]), float) / HB
        return mesh.T_kin_ir_jc + np.diag(v) + lambda_coup * sw[:, None] * (0.5 * (Kr + Kr.T)) * sw[None, :]


def _trap(inter, system, omega):
    ac = float(system.Z1Z2) * alpha_EM
    if isinstance(inter, Local): return _LocalTrap(inter, system.M_R, omega, system.L, ac), 1.0
    if isinstance(inter, Nonlocal): return _NonlocalTrap(inter, system.M_R, omega, system.L, ac), 1.0
    if isinstance(inter, PereyBuck):
        return PereyBuckInteraction(system.M_R, omega, system.L, alpha_c=ac, coulomb_form=inter.coulomb, R_coul=inter.R_coul,
                                    V0=inter.V0, R_ws=inter.R, a_ws=inter.a, beta=inter.beta), 1.0
    if isinstance(inter, Separable):
        return SeparableInteraction(M_R=system.M_R, alpha_c=ac, omega=omega, l_ang=system.L, R_range=inter.R), inter.lam
    raise TypeError(f"unknown interaction {inter!r}")


def _n_states(system, omega_MeV, E_max):
    """States to certify: every oscillator level (2n + L + 3/2) omega below E_max, plus a margin (at least 25, the
    number used for the paper's data, so those tables are unchanged)."""
    return max(25, int((E_max / float(omega_MeV) - system.L - 1.5) / 2.0) + 4)


def trapped_levels(inter, system, omega_MeV, E_max_MeV=None, num_states=None, rtol=1e-10):
    """Trapped levels of interaction `inter` in the harmonic trap omega = omega_MeV (MeV).

    inter     : WoodsSaxon, Gaussian, Local, Tabulated (local) or PereyBuck, Nonlocal, TabulatedNonlocal, Separable
    system    : System (L, reduced mass, Z1Z2: the Coulomb force is added from Z1Z2 with inter.coulomb / R_coul)
    E_max_MeV : keep levels E < E_max (default system.E_cap_MeV), bound states (E < 0) included;  num_states: states certified (default: all
                oscillator levels below E_max plus a margin);  rtol: relative convergence in mesh size and box radius
    Returns the sorted level energies (relative motion, MeV).  Lagrange-mesh diagonalisation; raises if unconverged."""
    E_max = system.E_cap_MeV if E_max_MeV is None else E_max_MeV
    if hasattr(inter, "coulomb"): coulomb_tail_check(inter.coulomb, float(system.Z1Z2) * alpha_EM)
    n = _n_states(system, omega_MeV, E_max) if num_states is None else num_states
    trap, lam = _trap(inter, system, float(omega_MeV) / HB)
    ev = np.sort(np.asarray(TrappedStateSolver(trap).get_direct_spectrum(lambda_coup=lam, num_states=n, rtol=rtol,
                                                                           verbose=False), float)) * HB
    return ev[ev < E_max]


def level_table(inter, system, omegas_MeV, E_max_MeV=None, num_states=None, rtol=1e-10):
    """Levels on every trap frequency in omegas_MeV (MeV) -> {"omega_MeV": array, "E_MeV": array}, the table fit()
    takes (write it with tb.write_levels).  Other arguments as for trapped_levels."""
    w, E = [], []
    for om in omegas_MeV:
        ev = trapped_levels(inter, system, om, E_max_MeV, num_states, rtol)
        w += [float(om)] * len(ev); E += list(ev)
    return dict(omega_MeV=np.array(w), E_MeV=np.array(E))
