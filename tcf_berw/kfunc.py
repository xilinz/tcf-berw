"""The effective-range function K and the phase shift.
    neutral:  K = k^(2L+1) cot(delta)
    charged:  K_C = C_L(eta)^2 [(2L+1)!!]^2 k^(2L+1) cot(delta) + k^(2L+1) 2 eta v_L(eta) Re h(eta),
              eta = Z1Z2 alpha mu / k,  v_L = prod_{j<=L} (1 + eta^2 / j^2)."""
from __future__ import annotations

import numpy as np

from .core.Constants import hbarc as HBARC


def K_from_tan_delta(L, mass, alpha, k, tan_delta):
    """K from tan(delta) at momentum k (fm^-1); mass = M_R, alpha = Z1Z2 alpha_EM."""
    if alpha == 0.0:
        return float(k**(2*L+1)/tan_delta)
    from mpmath import mp
    from .core.coulomb_funcs import  coulomb_heta_ufunc

    eta = mass*alpha/k
    double_factorial = (float(np.prod(np.arange(2*L+1, 0, -2)))
                        if L > 0 else 1.0)
    C_l = float(mp.re(mp.coulombc(L, eta)))
    C_scale = (C_l*double_factorial)**2*k**(2*L+1)
    v_L = (float(np.prod([1.0+eta**2/j**2 for j in range(1, L+1)]))
           if L > 0 else 1.0)
    H_term = (k**(2*L+1)*2.0*eta*v_L
              * np.real(complex(coulomb_heta_ufunc(eta))))
    return float(C_scale/tan_delta+H_term)


def delta_from_K(K, E_nat, L, M_R, alpha_c=0.0):
    """Invert the (Coulomb-modified) effective-range function K -> delta [rad].

    Exact inverse of the forward relation used by ws_free_space_K /
    separable_free_K.FreeSpaceSolver, so it matches the extractor's fitted K:

      neutral (alpha_c == 0):  K = k^{2L+1} cot(delta)
      charged (alpha_c != 0):  K = C_L(eta)^2 [(2L+1)!!]^2 k^{2L+1} cot(delta)
                                   + k^{2L+1} 2 eta v_L Re[h(eta)]
        eta   = alpha_c * M_R / k         (Sommerfeld parameter, alpha_c=Z1Z2 alpha_EM)
        v_L   = prod_{j=1..L} (1 + eta^2/j^2)
        C_L   = mpmath Coulomb C_L(eta)

    Returns delta in radians on (0, pi) via arctan2(1, cot).  Verified to
    reproduce the exact free-space delta to ~1e-14 deg for L=0..4, Z1Z2=0,8.
    """
    K = np.atleast_1d(np.asarray(K, float))
    E = np.atleast_1d(np.asarray(E_nat, float))
    mu_MeV = M_R * HBARC
    dfac = float(np.prod(np.arange(2 * L + 1, 0, -2))) if L > 0 else 1.0
    charged = (alpha_c != 0.0)
    if charged:
        from mpmath import mp as _mp
        from .core.coulomb_funcs import  coulomb_heta_ufunc as _heta
    out = np.empty(np.broadcast(K, E).shape, float)
    Kb, Eb = np.broadcast_arrays(K, E)
    for idx in range(out.size):
        En = float(Eb.flat[idx]); Kv = float(Kb.flat[idx])
        k = np.sqrt(2.0 * mu_MeV * En * HBARC) / HBARC
        if charged:
            eta = alpha_c * mu_MeV / (HBARC * k)
            C_l = float(_mp.re(_mp.coulombc(L, eta)))
            C_scale = (C_l * dfac) ** 2 * (k ** (2 * L + 1))
            v_L = np.prod([1.0 + (eta ** 2 / j ** 2)
                           for j in range(1, L + 1)]) if L > 0 else 1.0
            H_term = (k ** (2 * L + 1)) * 2.0 * eta * v_L * np.real(complex(_heta(eta)))
            cot = (Kv - H_term) / C_scale
        else:
            cot = Kv / (k ** (2 * L + 1))
        out.flat[idx] = np.arctan2(1.0, cot)
    return out.reshape(Kb.shape)
