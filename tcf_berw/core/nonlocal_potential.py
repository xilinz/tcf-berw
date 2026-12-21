"""Perey-Buck nonlocal Woods-Saxon: partial-wave kernel, trapped Hamiltonian, Nystrom free-space K."""


import numpy as np


from scipy.special import ive


from .Constants import hbarc, alpha_EM


def pb_radial_kernel_MeV_per_fm(r, rp, L, V0, R, a, beta):
    """Partial-wave Perey-Buck kernel V_L(r, r') in MeV/fm (attractive for V0 > 0).  Broadcasts."""
    r = np.asarray(r, float); rp = np.asarray(rp, float)
    z = 2.0 * r * rp / beta ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.sqrt(2.0 * np.pi * z) * ive(L + 0.5, z) * np.exp(-((r - rp) / beta) ** 2) / (np.sqrt(np.pi) * beta)
    h = np.where(z > 0, h, 0.0)
    U = -V0 / (1.0 + np.exp((0.5 * (r + rp) - R) / a))
    return U * h


class PereyBuckInteraction:
    """Trap-embedded Perey-Buck nonlocal WS + (erf|point) Coulomb.  Mirrors the repository API."""

    def __init__(self, M_R, omega, l_ang, V0, R_ws, a_ws, beta, alpha_c=0.0, coulomb_form="erf", R_coul=1.5):
        self.M_R = float(M_R); self.omega = float(omega); self.l = int(l_ang)
        self.V0 = float(V0); self.R_ws = float(R_ws); self.a_ws = float(a_ws); self.beta = float(beta)
        self.alpha_c = float(alpha_c); self.coulomb_form = coulomb_form; self.R_coul = float(R_coul)
        self.R = float(R_ws)

    def v_trap(self, r):
        return 0.5 * self.M_R * self.omega ** 2 * r ** 2

    def v_centrifugal(self, r):
        return np.zeros_like(r) if self.l == 0 else self.l * (self.l + 1) / (2.0 * self.M_R * r ** 2)

    def v_coulomb(self, r):
        if self.alpha_c == 0.0:
            return np.zeros_like(r)
        from .coulomb_forms import v_coulomb as _vc
        return _vc(np.asarray(r, float), self.alpha_c, self.coulomb_form, self.R_coul)

    def nonlocal_matrix(self, mesh, lambda_coup=1.0):
        r = np.asarray(mesh.r_ir_wo_wts, float); sw = np.sqrt(np.asarray(mesh.w_ir_wo_wts, float) * mesh.a)
        K = pb_radial_kernel_MeV_per_fm(r[:, None], r[None, :], self.l, self.V0, self.R_ws, self.a_ws, self.beta) / hbarc
        K = 0.5 * (K + K.T)
        return lambda_coup * sw[:, None] * K * sw[None, :]

    def assemble_internal_hamiltonian(self, mesh, lambda_coup=1.0):
        r = np.asarray(mesh.r_ir_wo_wts, float)
        return (mesh.T_kin_ir_jc + np.diag(self.v_trap(r) + self.v_centrifugal(r) + self.v_coulomb(r))
                + self.nonlocal_matrix(mesh, lambda_coup))


def _coulomb_FG(L, eta, rho):
    """Regular/irregular Coulomb (Riccati when eta = 0) functions and rho-derivatives (mpmath)."""
    from mpmath import mp, coulombf, coulombg, sqrt as msqrt
    mp.dps = 30
    F = coulombf(L, eta, rho); G = coulombg(L, eta, rho)
    F1 = coulombf(L + 1, eta, rho); G1 = coulombg(L + 1, eta, rho)
    c = (L + 1) / rho + eta / (L + 1); s = msqrt((L + 1) ** 2 + eta ** 2) / (L + 1)
    return float(F), float(c * F - s * F1), float(G), float(c * G - s * G1)


def pb_kernel_nat(L, V0, R_ws, a_ws, beta, lambda_coup=1.0):
    """Perey-Buck partial-wave kernel in natural units (fm^-2): lambda_coup V_L(r, r') / hbarc."""
    return lambda r, rp: lambda_coup * pb_radial_kernel_MeV_per_fm(r, rp, L, V0, R_ws, a_ws, beta) / hbarc


def panel_gauss(r_max, panel, n_per):
    """Composite Gauss-Legendre rule on [0, r_max]: panels of width `panel` fm, n_per nodes each -> (nodes, weights)."""
    x, w = np.polynomial.legendre.leggauss(n_per)
    edges = np.arange(0.0, r_max, panel)
    if len(edges) > 1 and np.isclose(edges[-1], r_max, atol=0., rtol=1e-14):
        edges = edges[:-1]
    edges = np.append(edges, r_max)
    r = np.concatenate([0.5 * (b - a) * x + 0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])])
    wq = np.concatenate([0.5 * (b - a) * w for a, b in zip(edges[:-1], edges[1:])])
    return r, wq


def nystrom_free_space_K(M_R, L, E_nat, kern_nat, Z1Z2=0, R_coul=1.5, coulomb_form="erf", r_max=16.0,
                         panel=0.5, n_per=12, r_match=18.0, rtol=1e-12, atol=1e-30, r0=1e-6, atol_cols=1e-20):
    """Free-space K for a general nonlocal kernel V(r, r') [fm^-2] (+ local Coulomb).

    Nystrom:  (V u)(r) = sum_j V(r, r_j) c_j,  c_j = w_j u(r_j)  on a panel Gauss-Legendre grid of [0, r_max].
    u = u0 + sum_j c_j v_j,  v_j'' - q v_j = 2M V(r, r_j) (smooth kernel column as source, zero at the origin),
    u0 regular homogeneous solution.  Collocation at the nodes:  (I - W Vv) c = W u0.
    tan(delta) = b/a with a from the match at r_match and b from the Wronskian integral identity
    b W = 2M int F (V_sr u) dr (no cancellation at small delta).  Independent of jitr and the Lagrange mesh.
    Returns (delta, K) with the repository K convention."""
    from scipy.integrate import solve_ivp
    from scipy.special import erf as _erf
    from mpmath import coulombf
    from .coulomb_forms import erf_width
    from ..kfunc import K_from_tan_delta as _coulomb_modified_K
    alpha = Z1Z2 * alpha_EM
    E = np.atleast_1d(np.asarray(E_nat, float)); L = int(L)
    rq, wq = panel_gauss(r_max, panel, n_per); nq = len(rq)
    Vqq = kern_nat(rq[:, None], rq[None, :]); Vqq = 0.5 * (Vqq + Vqq.T)
    from .coulomb_forms import point_like
    b_e = erf_width(R_coul) if (alpha and not callable(coulomb_form) and coulomb_form == "erf") else None

    def vc(r):
        if alpha == 0.0: return 0.0 * r
        if callable(coulomb_form): return np.asarray(coulomb_form(r), float) / hbarc
        if coulomb_form == "erf": return alpha * _erf(r / b_e) / r
        if coulomb_form == "point": return alpha / r
        raise ValueError(coulomb_form)
    rmax = r_max
    out_d, out_K = [], []
    for En in E:
        k = np.sqrt(2.0 * M_R * En)

        def rhs(r, y):
            q = L * (L + 1) / r ** 2 + 2.0 * M_R * (vc(r) - En)
            dy = np.empty_like(y)
            dy[0::2] = y[1::2]
            dy[1::2] = q * y[0::2]
            dy[3::2] += 2.0 * M_R * kern_nat(r, rq)
            return dy
        a1 = M_R * alpha / (L + 1) if point_like(coulomb_form, alpha) else 0.0   # Frobenius r^(L+1) (1 + a1 r)
        y0 = np.zeros(2 * (nq + 1)); y0[0] = r0 ** (L + 1) * (1.0 + a1 * r0); y0[1] = r0 ** L * ((L + 1) + (L + 2) * a1 * r0)
        te = np.append(rq, rmax)
        # per-component absolute tolerance: the homogeneous solution starts at r0^(L+1) and needs atol ~ 1e-30; the
        # kernel-driven columns do not (errors near the origin excite only solutions that decay outward), and a tight
        # atol there makes the integrator resolve interpolation noise of a tabulated kernel step by step
        at = np.full(len(y0), atol_cols); at[:2] = atol
        s1 = solve_ivp(rhs, (r0, rmax), y0, method="DOP853", rtol=rtol, atol=at, t_eval=te)
        if not s1.success:
            raise ArithmeticError(s1.message)
        Y = s1.y[0::2, :-1]                  # (nq+1, nq): row 0 = u0, row 1+j = v_j at the nodes
        A = np.eye(nq) - wq[:, None] * Y[1:].T
        c = np.linalg.solve(A, wq * Y[0])
        uq = Y[0] + c @ Y[1:]
        yend = s1.y[:, -1]
        u = yend[0] + c @ yend[2::2]; up = yend[1] + c @ yend[3::2]
        s2 = solve_ivp(lambda r, y: [y[1], (L * (L + 1) / r ** 2 + 2.0 * M_R * (vc(r) - En)) * y[0]],
                       (rmax, r_match), [u, up], method="DOP853", rtol=rtol, atol=atol)
        if not s2.success:
            raise ArithmeticError(s2.message)
        u, up = s2.y[0, -1], s2.y[1, -1]
        eta = M_R * alpha / k if alpha else 0.0
        F, Fp, G, Gp = _coulomb_FG(L, eta, k * r_match); Fp *= k; Gp *= k
        W = F * Gp - Fp * G
        a_ = (u * Gp - up * G) / W
        Fq = np.array([float(coulombf(L, eta, k * x)) for x in rq])
        nl = Vqq @ c
        dvc = (vc(rq) - alpha / rq) if alpha else 0.0
        b_ = 2.0 * M_R * np.sum(wq * Fq * (nl + dvc * uq)) / W
        td = b_ / a_
        out_d.append(np.arctan(td)); out_K.append(_coulomb_modified_K(L, M_R, alpha, k, td))
    return np.array(out_d), np.array(out_K)
