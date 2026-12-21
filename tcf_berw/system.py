"""The two-cluster system in one partial wave, and the dimensionless variables of the expansion."""
from __future__ import annotations

import dataclasses as dc

import numpy as np

from .core.Constants import alpha_EM, hbarc as HB


@dc.dataclass(frozen=True)
class System:
    """The two-cluster system in one partial wave, and the fit window.

    Construct with System.from_mass(L, mass_MeV, Z1Z2=0, E_cap_MeV=40) (reduced mass in MeV), or directly:

    L         : int    orbital angular momentum of the partial wave (any L >= 0; validated for L <= 4)
    M_R       : float  reduced mass in fm^-1 (divide the mass in MeV by hbar c, e.g. 938.92 MeV gives 4.7582 fm^-1)
    Z1Z2      : float  product of the cluster charges (0: neutral); the Coulomb force is Z1Z2 alpha_EM / r at long range
    E_cap_MeV : float  fit window: eligible levels with |E| <= E_cap_MeV (relative-motion energy, MeV) are used
                       (validated at 40 MeV with a reduced mass of 938.92 MeV)

    pole_count : number of background poles at every frequency (151 by default).
    shoot_max_MeV : refine charged poles by shooting up to this energy (default 150 MeV).

    The read-only property System.mu is the highest subtracted Taylor degree
    (L + 1). Including the constant gives L + 2 terms and the pole factor
    (E / E_pole)^(L + 2). The reduced mass is stored in M_R.

    Other derived properties are alpha_c = Z1Z2 alpha_EM, q_max (E_cap in
    Q_E units) and scale (response unit). In natural units,
    Q_E = 2 M_R E = k^2 (fm^-2), Q_om = (M_R omega)^2 (fm^-4), and the response K_raw is in fm^-(2L+1).
    Frozen: create a new System to change anything."""
    L: int
    M_R: float
    Z1Z2: float = 0.0
    E_cap_MeV: float = 40.0

    pole_count: int = 151
    shoot_max_MeV: float = 150.0

    def __post_init__(self):
        if isinstance(self.L, (bool, np.bool_)) or not isinstance(self.L, (int, np.integer)) or self.L < 0:
            raise ValueError("L must be a nonnegative integer")
        if not np.isfinite(self.M_R) or self.M_R <= 0:
            raise ValueError("The reduced mass must be finite and positive")
        if not np.isfinite(self.Z1Z2):
            raise ValueError("Z1Z2 must be finite")
        if not np.isfinite(self.E_cap_MeV) or self.E_cap_MeV <= 0:
            raise ValueError("E_cap_MeV must be finite and positive")
        if type(self.pole_count) is not int or self.pole_count < 2:
            raise ValueError("pole_count must be an integer of at least two")
        if not np.isfinite(self.shoot_max_MeV) or self.shoot_max_MeV <= 0:
            raise ValueError("shoot_max_MeV must be finite and positive")

    @classmethod
    def from_mass(cls, L, mass_MeV, Z1Z2=0.0, E_cap_MeV=40.0, *, pole_count=151, shoot_max_MeV=150.0):
        """System from the reduced mass mu c^2 in MeV (not the cluster masses), e.g. 469.45 for two nucleon masses."""
        return cls(L=L, M_R=float(mass_MeV) / HB, Z1Z2=float(Z1Z2), E_cap_MeV=float(E_cap_MeV),
                   pole_count=pole_count, shoot_max_MeV=shoot_max_MeV)

    @property
    def alpha_c(self):
        """Coulomb strength Z1Z2 alpha_EM (dimensionless); 0 for neutral systems."""
        return float(self.Z1Z2) * alpha_EM if self.Z1Z2 else 0.0

    @property
    def mu(self):
        """Highest Taylor degree removed from each pole (L + 1, giving L + 2 subtractions)."""
        return self.L + 1

    def Q_E(self, E):
        """Energy variable 2 M_R E = k^2 (fm^-2; E in fm^-1)."""
        return 2.0 * self.M_R * np.asarray(E)

    def Q_om(self, omega):
        """Trap variable (M_R omega)^2 (fm^-4; omega in fm^-1), proportional to omega^2."""
        return (self.M_R * np.asarray(omega)) ** 2

    @property
    def scale(self):
        """Response unit s = 1: the fitted response is U0 + U_cal in fm^-(2L+1) (kept as an attribute for clarity)."""
        return 1.0

    @property
    def q_max(self):
        """The energy window E <= E_cap in Q_E units (k^2 at E_cap, fm^-2)."""
        return 2.0 * self.M_R * self.E_cap_MeV / HB
