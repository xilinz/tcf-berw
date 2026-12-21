"""Independent radial references and the amplitude pole conditions in Supplement S3–S4."""
from pathlib import Path
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import digamma, erf, hyperu

import tcf_berw as tb
from tcf_berw.core.Constants import alpha_EM, hbarc

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "shallow_bound_states"
CASES = ("ws_Z0_L0", "ws_Z0_L1", "gauss_Z8_L0")
PROBES = np.array([0.25, 1., 2.])  # MeV


def interaction(case, poles=151):
    """Return the application system and short-range interaction of Supplement S4."""
    if case not in CASES:
        raise ValueError(case)
    charged = case == CASES[2]
    ell = int(case[-1])
    system = tb.System(L=ell, M_R=4.758193725444, Z1Z2=8 if charged else 0, pole_count=poles)
    potential = (tb.solvers.Gaussian() if charged else
                 tb.solvers.WoodsSaxon(V0=91. if ell else 31., R=1.5, a=.5))
    return system, potential


def binding_energy(free):
    """Find the single shallow root of Eq. (S18) in the 0–5 MeV benchmark interval.

    Evaluate the fitted Chebyshev series beyond the bottom trapped energy.
    Solve for the root again after each frequency deletion.
    """
    s = free.system
    ell = s.L
    if s.Z1Z2 and ell != 0:
        raise ValueError("The charged pole condition here applies to the S wave only.")
    if free.quick or len(free.cj) < 2:
        raise ValueError("The pole uncertainty requires frequency-deletion fits.")
    lo, hi = free.t_range

    def root(coef):
        def inverse(B):
            kappa = np.sqrt(2*s.M_R*B/hbarc)
            x = 2*(-kappa**2-lo)/(hi-lo)-1
            K = free.scale*np.polynomial.chebyshev.chebval(x, coef)
            if s.Z1Z2:
                kc = s.Z1Z2*s.M_R*alpha_EM
                y = kc/kappa
                return K-2*kc*(digamma(y)+0.5/y-np.log(y))
            return K+(-1)**ell*kappa**(2*ell+1)

        grid = np.linspace(1e-6, 5., 801)
        values = inverse(grid)
        changes = np.flatnonzero(np.diff(np.signbit(values)))
        if len(changes) != 1 or not np.all(np.isfinite(values)):
            raise ValueError("Expected one isolated sign change in the shallow binding interval.")
        j = changes[0]
        return brentq(inverse, grid[j], grid[j+1], xtol=1e-13)

    replicates = np.array([root(coef) for coef in free.cj])
    return root(free.c), np.std(replicates)*np.sqrt(len(replicates)-1)


def reference(case):
    """Match the regular radial solution to a decaying exterior at two radii."""
    s, potential = interaction(case)
    ell, mass = s.L, s.M_R
    alpha = s.Z1Z2*alpha_EM
    b = 1.5*np.sqrt(.4)  # Gaussian charge distribution in S4

    def residual(B, radius):
        kappa = np.sqrt(2*mass*B/hbarc)

        def radial(r, u):
            v = potential.V(r)/hbarc + alpha*erf(r/b)/r
            return [u[1], (2*mass*v + kappa**2 + ell*(ell+1)/r**2)*u[0]]

        start = 1e-6
        sol = solve_ivp(radial, (start, radius), [start, ell+1], method="DOP853",
                        rtol=1e-13, atol=1e-15)
        if not sol.success:
            raise RuntimeError(sol.message)
        u, du = sol.y[:, -1]
        if alpha:
            # Log derivative of W_{-eta,1/2}(2 kappa r) via Tricomi U.
            a, x = 1 + mass*alpha/kappa, 2*kappa*radius
            deriv = 1/radius-kappa-2*kappa*a*hyperu(a+1, 3, x)/hyperu(a, 2, x)
        else:
            # Decaying neutral exterior for ell = 0 or 1.
            deriv = -kappa-ell/(radius*(1+kappa*radius))
        return du-deriv*u

    energies = [brentq(residual, .5, 5., args=(r,), xtol=1e-13) for r in (16., 24.)]
    np.testing.assert_allclose(*energies, atol=1e-9, rtol=0)
    K = tb.solvers.free_K(potential, s, PROBES, tol=1e-11, max_steps=9)
    return dict(B_MeV=energies, E_MeV=PROBES.tolist(), K=K.tolist())


if __name__ == "__main__":
    for name in CASES:
        values = reference(name)
        (DATA/name/"reference.json").write_text(json.dumps(values, indent=2)+"\n")
        print(name, "binding energies at 16 and 24 fm (MeV)", *values["B_MeV"])

