"""The extracted free-space K(E) as an exact, callable function.

The free-space part of the fit is a Chebyshev series in the mapped energy, sum_a c_a T_a(t_E) (the b = 0 terms of
the (E, omega^2) expansion).  K(E) is the regularized fit at the cross-validated choice; the band is the
delete-one-trap-frequency jackknife (choice redone near the full-data choice in every replicate).  Both are stored as
coefficients, so the series can be evaluated directly at each requested energy.

    k = res.free                     # or tb.load_K("results/case")
    k(E_MeV)                         # K(E) in fm^-(2L+1)
    k.band(E_MeV)                    # quoted uncertainty: the jackknife spread of the replicates
    k.phase_deg(E_MeV)               # phase shift (Coulomb-modified for Z1Z2 != 0)
    k.E_range_MeV                    # the fitted window (lowest, highest level used); outside it K is
                                     # extrapolated, with an ExtrapolationWarning on every call
"""
from __future__ import annotations

import dataclasses as dc
import functools
import json
import threading

import numpy as np

from .alerts import warn, ExtrapolationWarning

_DEPTH = threading.local()          # one range check per user-level call (band() evaluates K rows several times)


def _once(method):
    @functools.wraps(method)
    def wrapped(self, *a, **k):
        d = getattr(_DEPTH, "n", 0); _DEPTH.n = d + 1
        if d == 0: _DEPTH.checked = False
        try:
            return method(self, *a, **k)
        finally:
            _DEPTH.n = d
    return wrapped
from .core.Constants import hbarc as HB
from .kfunc import delta_from_K
from .system import System
from .protocol import fit as PF


@dc.dataclass
class FreeK:
    """The extracted free-space K(E) (Result.free, or tb.load_K(prefix)).  Energies in MeV, K in fm^-(2L+1).

    Methods (E: scalar or array, MeV)
    ---------------------------------
    K(E)                   K(E): the series runs from min(0, lowest level used) to E_cap (t_range); below threshold
                           it is K continued to E < 0 (the phase shift is not defined there); where no level constrains it (below
                           the lowest or above the highest level used) and above E_cap an ExtrapolationWarning
    band(E)                quoted uncertainty: delete-one-trap-frequency jackknife of the procedure (NaN for a quick fit)
    post_sd(E)             posterior sd of the regularized fit at the choice (a diagnostic, not part of the band)
    replicates(E)          K of every jackknife replicate (n_omega, len(E))
    phase_deg(E, K=None)   phase shift in degrees (Coulomb-modified for Z1Z2 != 0; NaN for E <= 0)
    phase_band_deg(E)      phase-shift uncertainty (degrees), by symmetric variation of K by band(E)
    save(path)             JSON; load with tb.load_K(path)

    Stored fields: system; a (Chebyshev orders of the free-space terms); t_range (Q_E interval mapped to t in
    [-1, 1]); E_range_MeV (lowest and highest level used); scale; c, C (coefficients and their posterior covariance at
    the choice); cj (coefficients of the delete-one-trap-frequency replicates); quick (True for a quick fit)."""
    system: System
    a: np.ndarray                    # Chebyshev orders of the b = 0 terms
    t_range: tuple                   # Q_E interval mapped to t in [-1, 1]
    E_range_MeV: tuple               # fitted window (lowest and highest level used)
    scale: float                     # K = scale * sum_a c_a T_a(t_E)
    c: np.ndarray                    # (n_a,)          coefficients at the choice
    C: np.ndarray                    # (n_a, n_a)      their posterior covariance (diagnostic)
    cj: np.ndarray                   # (n_omega, n_a)  delete-one-trap-frequency replicates
    quick: bool = False              # quick fit (fixed orders): central value only, band is NaN

    # ------------------------------------------------------------------ evaluation
    def _rows(self, E_MeV):
        E = np.atleast_1d(np.asarray(E_MeV, float))
        if not getattr(_DEPTH, "checked", False):
            _DEPTH.checked = getattr(_DEPTH, "n", 0) > 0
            self._check_range(E)
        Q = np.asarray(self.system.Q_E(E / HB), float); t0, t1 = self.t_range
        t = 2.0 * (Q - t0) / (t1 - t0) - 1.0
        return np.column_stack([PF._cheb_T(int(k), t) for k in self.a])

    def _check_range(self, E):
        lo, hi = self.E_range_MeV
        fin = np.isfinite(E)
        cap = float(self.system.E_cap_MeV); t_top = self.t_range[1]
        bot = float(self.t_range[0] / self.system.Q_E(1.0 / HB))          # start of the expansion interval (MeV, <= 0)
        tol = 1e-12 * max(abs(lo), abs(hi))
        above = fin & (E > hi * (1 + 1e-12)); below = fin & (E < lo - tol) & (E >= bot - tol); neg = fin & (E < bot - tol)
        inside = above & (np.asarray(self.system.Q_E(E / HB), float) <= t_top * (1 + 1e-12))    # up to the interval end
        beyond = above & ~inside
        if inside.any():
            warn(f"{int(inside.sum())} energies between the highest level used ({hi:.6g} MeV) and the end of the "
                 f"expansion interval (E_cap = {cap:g} MeV): inside the interval but not constrained by levels there, "
                 f"like the region below the lowest level", category=ExtrapolationWarning)
        if beyond.any():
            top = float(t_top / self.system.Q_E(1.0 / HB)); far = float(np.max(E[beyond] - top)) / (top - lo)
            warn(f"{int(beyond.sum())} energies above the end of the expansion interval ({top:.6g} MeV; up to {far:.2g} "
                 f"window widths beyond it): K is extrapolated, a series fitted below can depart from the true function "
                 f"quickly, and the band does not cover extrapolation.  The levels used are those below E_cap = "
                 f"{cap:g} MeV inside their trap frequency's calibration coverage; the fit's hyper['alerts'] lists "
                 f"what was dropped and why", category=ExtrapolationWarning)
        if below.any():
            warn(f"{int(below.sum())} energies between threshold and the lowest level used ({lo:.6g} MeV): inside the "
                 f"expansion interval, which starts at E = 0, but not constrained by levels there; on the validation "
                 f"cases the error there stays within about twice the band", category=ExtrapolationWarning)
        if neg.any():
            where = ("below threshold: K is the continuation of the fitted series to E < 0" if bot >= 0 else
                     f"below the lowest bound-state level used ({lo:.6g} MeV, the start of the expansion interval): "
                     f"K is the continuation of the fitted series there")
            warn(f"{int(neg.sum())} energies {where} (a true extrapolation of the expansion interval); the band does "
                 f"not cover it", category=ExtrapolationWarning)

    def __call__(self, E_MeV):
        return self.K(E_MeV)

    @_once
    def K(self, E_MeV):
        return (self._rows(E_MeV) @ self.c) * self.scale

    @_once
    def replicates(self, E_MeV):
        g = self._rows(E_MeV)
        if self.quick: return np.full((0, len(g)), np.nan)
        return (self.cj @ g.T) * self.scale

    @_once
    def band(self, E_MeV):
        g = self._rows(E_MeV)
        if self.quick: return np.full(len(g), np.nan)
        Kj = self.cj @ g.T; n = len(Kj)
        return np.sqrt((n - 1) / n * np.sum((Kj - Kj.mean(axis=0)) ** 2, axis=0)) * self.scale

    @_once
    def post_sd(self, E_MeV):
        g = self._rows(E_MeV)
        if self.quick: return np.full(len(g), np.nan)
        return np.sqrt(np.maximum(np.einsum("ei,ij,ej->e", g, self.C, g), 0.0)) * self.scale

    @_once
    def phase_deg(self, E_MeV, K=None):
        E = np.atleast_1d(np.asarray(E_MeV, float)); s = self.system; pos = E > 0; out = np.full(E.shape, np.nan)
        if (~pos).any(): warn("phase shift requested at E <= 0: undefined there, NaN returned")
        if pos.any():
            Kp = self.K(E[pos]) if K is None else np.broadcast_to(np.asarray(K, float), E.shape)[pos]
            out[pos] = np.degrees(delta_from_K(Kp, E[pos] / HB, s.L, s.M_R, s.alpha_c))
        return out

    @_once
    def phase_band_deg(self, E_MeV):
        """Phase-shift uncertainty (deg) from half the phase difference at K + band and K - band."""
        E = np.atleast_1d(np.asarray(E_MeV, float)); K = self.K(E); dK = self.band(E)
        return np.abs(self.phase_deg(E, K + dK) - self.phase_deg(E, K - dK)) / 2.0

    # ------------------------------------------------------------------ persistence
    def to_dict(self):
        s = self.system
        return dict(system=dict(L=s.L, M_R=s.M_R, Z1Z2=s.Z1Z2, E_cap_MeV=s.E_cap_MeV), a=self.a.tolist(),
                    t_range=list(map(float, self.t_range)), E_range_MeV=list(map(float, self.E_range_MeV)),
                    scale=float(self.scale), c=self.c.tolist(), C=self.C.tolist(), cj=self.cj.tolist(), quick=self.quick)

    @classmethod
    def from_dict(cls, d):
        return cls(system=System(**d["system"]), a=np.array(d["a"], int), t_range=tuple(d["t_range"]),
                   E_range_MeV=tuple(d["E_range_MeV"]), scale=float(d["scale"]), c=np.array(d["c"], float),
                   C=np.array(d["C"], float), cj=np.array(d["cj"], float), quick=bool(d.get("quick", False)))

    def save(self, path):
        json.dump(self.to_dict(), open(path, "w"))


def load_K(prefix_or_path):
    """FreeK from save_result's {prefix}_K.json (or the path of that file)."""
    p = prefix_or_path if str(prefix_or_path).endswith(".json") else f"{prefix_or_path}_K.json"
    return FreeK.from_dict(json.load(open(p)))


# ---------------------------------------------------------------------- construction from a fit
def build(system, terms, t_range, E_range_MeV, scale, sel):
    """FreeK from the Selection `sel` of a full fit (tcf_berw.protocol.fit.select_and_jackknife)."""
    B = [i for i, t in enumerate(terms) if t[1] == 0]; a = np.array([terms[i][0] for i in B], int)
    Pb = sel.P[B]
    return FreeK(system=system, a=a, t_range=tuple(map(float, t_range)), E_range_MeV=tuple(map(float, E_range_MeV)),
                 scale=float(scale), c=np.asarray(sel.c)[B], C=Pb @ Pb.T, cj=np.asarray(sel.rep_c)[:, B])
