"""Test data, not used by fit(): trapped levels and the exact free-space K for a potential you choose.

    import numpy as np, tcf_berw as tb
    system = tb.System.from_mass(L=0, mass_MeV=469.45, Z1Z2=8)
    ws  = tb.solvers.WoodsSaxon(V0=60.0, R=1.5, a=0.5)           # + erf Coulomb (R_coul = 1.5 fm) from Z1Z2
    r   = tb.solvers.potential_mesh(120, 20.0)                   # or your own potential as a table on these nodes:
    tab = tb.solvers.Tabulated(r, ws.V(r))                       # V in MeV at r in fm; TabulatedNonlocal for V_L(r, r')
    levels = tb.solvers.level_table(tab, system, omegas_MeV=np.linspace(1, 5, 25))   # {omega_MeV, E_MeV}
    K_true = tb.solvers.free_K(tab, system, [10.0, 20.0, 30.0])  # exact K, fm^-(2L+1)

Interactions (tcf_berw.solvers.interactions): WoodsSaxon, Gaussian, Local(V=callable), Tabulated (local, MeV vs fm);
PereyBuck, Nonlocal(kernel=callable), TabulatedNonlocal (partial-wave kernel, MeV/fm); Separable.  The tables are the
nuclear part: Coulomb is added from system.Z1Z2 (coulomb="erf" with R_coul in fm, "point", or your own function
V_C(r) -> MeV, the full Coulomb potential, for local and nonlocal interactions alike; see help(tb.solvers.Local)):
    pot = tb.solvers.TabulatedNonlocal(r, V, coulomb=lambda r: my_V_C_MeV(r))
Command line: python -m tcf_berw.solvers mesh | levels | exact-K  (--help for the options).
"""
from .interactions import potential_mesh, Local, Tabulated, Nonlocal, TabulatedNonlocal, WoodsSaxon, Gaussian, PereyBuck, Separable
from .levels import trapped_levels, level_table
from .free import free_K
from ..core.Constants import alpha_EM as _a, hbarc as _hc

E2_MEV_FM = _a * _hc          # e^2 = alpha_EM hbar c in MeV fm, for Coulomb potentials passed as functions

__all__ = ["E2_MEV_FM", "potential_mesh", "Local", "Tabulated", "Nonlocal", "TabulatedNonlocal", "WoodsSaxon", "Gaussian", "PereyBuck", "Separable", "trapped_levels", "level_table", "free_K"]
