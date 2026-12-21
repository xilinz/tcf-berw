"""Calibration: a separable interaction whose free-space K is known exactly, placed in the same traps.

On each trap frequency the calibration's levels E_j give U_corr(E_j) = K_cal(E_j) - U0(E_j); a per-slice Chebyshev
fit of U_corr carries it to the application's levels.  The calibration uses POINT Coulomb; the application may have
any short-range charge distribution.  Default: Gaussian separable form factor, R = 1 fm, lambda = 1 (finite-range
calibration).  The calibration's own trap contamination scales as R^(3 - 2L); it is absorbed by the extraction
(gauge freedom), so R = 1 fm serves every partial wave.
"""
from __future__ import annotations

import dataclasses as dc

import hashlib
import os

import numpy as np
from numpy.polynomial.chebyshev import chebfit, chebval

from .alerts import warn
from .background import U0, save_npz, load_npz, background, POLE_RTOL
from .core.Constants import hbarc as HB
from .core.separable_free_K import FreeSpaceSolver
from .core.separable import SeparableInteraction
from .core.trapped import TrappedStateSolver
from .protocol.calerr import CalSlices
from .system import System

E_CAL_MAX_MeV = 120.0      # calibration levels generated up to max(this, 1.1 E_cap) (the fit window is E_cap)
N_STATES = 25
R_GREEN_MIN = 0.5          # fm, solver switch only
MESH_RTOL = 1e-10
GREEN_RTOL = 1e-13
# The acceptance threshold excludes the interpolation point above the window.
CAL_MIN_LEVELS = "L+3"


def _level_count(value, name):
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        alternative = " or 'L+3'" if name == "cal_min_levels" else ""
        raise ValueError(f"{name} must be a positive integer{alternative}, got {value!r}")
    return int(value)


def min_levels_for(system, value=None):
    """Resolve the per-frequency minimum to a level count for this partial wave."""
    v = CAL_MIN_LEVELS if value is None else value
    if isinstance(v, str) and v.replace(" ", "").upper() == "L+3":
        return system.L + 3
    return _level_count(v, "cal_min_levels")


class CoverageError(ValueError):
    """The calibration levels do not cover the fit window on any usable trap frequency."""


@dc.dataclass(frozen=True)
class SeparableCalibration:
    """The calibration interaction: separable potential lam |g><g| with g(r) = N_L r^(L+1) exp(-r^2 / 2 R^2),
    N_L = (2 mu R^(2L+5))^(-1/2), plus point Coulomb.

    R   : float  range of the form factor (fm). The default 1.0 fm was tested for L = 0 to 4.
    lam : float  dimensionless strength (default 1.0).
    solver : "auto" uses the trapped Green function below 0.5 fm and the Lagrange mesh otherwise.
             Select "mesh" or "green" to compare the two solvers at fixed R and lam. Check the
             separation of calibration levels from background poles at any range.
    precision : optional decimal digits (integer >= 30) to refine resolved neutral Gaussian
                calibration levels and evaluate K_exact - U0 before rounding. Both the initial
                spectrum and the subsequent extraction use double precision. Default: no refinement."""
    R: float = 1.0
    lam: float = 1.0
    solver: str = "auto"
    precision: int | None = None

    @property
    def resolved_solver(self):
        """Numerical method used for this calibration spectrum."""
        if self.solver == "auto":
            return "green" if self.R < R_GREEN_MIN else "mesh"
        return self.solver

    def __post_init__(self):
        if self.precision is not None and (not isinstance(self.precision, (int, np.integer))
                                           or self.precision < 30):
            raise ValueError("precision must be None or an integer >= 30 (decimal digits)")
        if self.solver not in ("auto", "green", "mesh"):
            raise ValueError("Calibration solver must be 'auto', 'green' or 'mesh'.")
        if not np.isfinite(self.R) or self.R <= 0:
            raise ValueError("The calibration range R must be finite and positive.")
        if not np.isfinite(self.lam) or self.lam == 0:
            raise ValueError("A finite, nonzero calibration strength lam is required.")


@dc.dataclass
class CalibrationData:
    """The calibration's trapped levels, one entry per level (all arrays of equal length, natural units):

    E       : level energies (fm^-1)                 omega   : their trap frequencies (fm^-1)
    U0      : the background pole sum U0(E, omega)   K_exact : the calibration's exact free-space K at E
    U_corr  : K_exact - U0 (property), what the per-frequency fits represent. With extended precision,
              refined_corr stores this difference evaluated before rounding and precision records
              the decimal digits used. Use U_corr to preserve this information.
    system, interaction : settings recorded by calibration_levels and preserved by save and load.
    alerts : pole-gap and roundoff warnings from the generation of this table.
    Older unrefined tables may omit these settings. Their U0 values are checked on reuse."""
    E: np.ndarray
    omega: np.ndarray
    U0: np.ndarray
    K_exact: np.ndarray
    refined_corr: np.ndarray | None = None
    precision: int | None = None
    system: System | None = None
    interaction: SeparableCalibration | None = None
    alerts: tuple[str, ...] = ()

    def __post_init__(self):
        if (self.precision is None) != (self.refined_corr is None):
            raise ValueError("Supply both refined_corr and precision for refined calibration data")
        if self.refined_corr is not None and np.shape(self.refined_corr) != np.shape(self.E):
            raise ValueError("Expected one refined correction per calibration level")

    @property
    def U_corr(self):
        return self.K_exact - self.U0 if self.refined_corr is None else self.refined_corr

    def save(self, path):
        extra = {} if self.precision is None else dict(refined_corr=self.refined_corr, precision=self.precision)
        if self.alerts:
            extra["alerts"] = np.asarray(self.alerts, dtype=str)
        if self.system is not None:
            extra.update(dc.asdict(self.system))
        if self.interaction is not None:
            extra.update(R=self.interaction.R, lam=self.interaction.lam, solver=self.interaction.solver)
        np.savez(path, E=self.E, omega=self.omega, U0=self.U0, K_exact=self.K_exact, **extra)

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            digits = int(d["precision"]) if "precision" in d else None
            system = None
            if "pole_count" in d:
                system = System(**{f.name: d[f.name].item() for f in dc.fields(System)})
            interaction = None
            if "R" in d and "lam" in d:
                interaction = SeparableCalibration(float(d["R"]), float(d["lam"]),
                                                   str(d.get("solver", "auto")), digits)
            return cls(d["E"], d["omega"], d["U0"], d["K_exact"], d.get("refined_corr"),
                       digits, system, interaction, tuple(d["alerts"].tolist()) if "alerts" in d else ())

    def _check_settings(self, system, cal):
        # Changing the fit window is allowed. The physical system and pole sum must match.
        if self.system is not None:
            keys = ("L", "M_R", "Z1Z2", "pole_count", "shoot_max_MeV")
            changed = [k for k in keys if getattr(self.system, k) != getattr(system, k)]
            if changed:
                raise ValueError("Saved calibration differs in " + ", ".join(changed)
                                 + ". Regenerate the calibration with the requested settings.")
        if self.interaction is not None:
            if (self.interaction.R, self.interaction.lam) != (cal.R, cal.lam):
                raise ValueError("Saved calibration interaction differs in R or lam. "
                                 "Use the original interaction or regenerate the calibration.")
        if self.precision is not None:
            if self.system is None or self.interaction is None:
                raise ValueError("Refined calibration lacks system or interaction settings. "
                                 "Regenerate it with calibration_levels before reuse.")
            if self.interaction.precision != self.precision:
                raise ValueError("Inconsistent saved calibration precision. Regenerate the calibration.")
            # The subtraction was performed before rounding. A rounded energy cannot
            # reliably reproduce U0 near a pole, and reuse must never run a root search.
            scale = np.abs(self.K_exact) + np.abs(self.U0)
            if not np.all(np.abs((self.K_exact - self.U0) - self.refined_corr)
                          <= 4 * np.finfo(float).eps * scale):
                raise ValueError("Inconsistent refined correction. Regenerate the calibration.")


def free_K_separable(system: System, cal: SeparableCalibration, E, *, return_diagnostics=False):
    """Separable K at energies E (fm^-1), in fm^-(2L+1).

    Each radial integral is checked against both a larger integration
    interval and a finer mesh. Neutral positive energies also admit an
    analytic fallback. Unresolved values raise ArithmeticError. Set
    return_diagnostics=True to obtain (values, per-energy checks).
    """
    fs = FreeSpaceSolver(SeparableInteraction(M_R=system.M_R, alpha_c=system.alpha_c, omega=0.0, l_ang=system.L,
                                              R_range=cal.R))
    results = [fs.converged_K(float(e), cal.lam) for e in np.atleast_1d(E)]
    values = np.array([value for value, _ in results])
    if return_diagnostics:
        return values, [record for _, record in results]
    return values


def deeper_bound_states(E, omega):
    """Levels of the deeper bound states, which fit() leaves out: (mask, notes).  E and omega in any one unit each.

    Between two adjacent bound states the partial-wave amplitude changes sign (both residues physical), through a pole of
    K (square wells; Blokhintsev et al., PRC 97, 024602 (2018)), a redundant S-matrix pole where K + kappa vanishes
    without a bound state (exponential tails), or a branch point (realistic amplitudes); so the expansion interval may
    reach below threshold only as far as the bound state closest to threshold.  Levels are counted, not signed: in one channel the levels do not cross, and
    each rises with omega (Hellmann-Feynman, dE/domega = mu omega <r^2> > 0), so a shallow bound state can be lifted
    above threshold at larger omega while the deeper ones stay below.  On the lowest trap frequency with a level below
    threshold, n + 1 such levels mean n deeper bound states; the n lowest levels of EVERY trap frequency are theirs and
    are left out, whatever their sign.  This assumes each trap frequency's table starts at its lowest level (tb.solvers
    tables do) and that the lowest trap frequency still binds the state closest to threshold.  As a check, any other
    level below that state's level at the lowest trap frequency (which is the bottom of its branch) is left out too:
    it belongs to a deeper bound state whose other levels are missing from the table."""
    E = np.asarray(E, float); w = np.asarray(omega, float); drop = np.zeros(len(E), bool); notes = []
    fin = np.isfinite(E)
    wneg = np.unique(w[fin & (E < 0)])
    if not len(wneg): return drop, notes
    w0 = wneg.min(); E0 = np.sort(E[fin & (w == w0) & (E < 0)]); n = len(E0) - 1; Es = E0[-1]
    if n > 0:
        for x in np.unique(w[fin]):
            idx = np.where(fin & (w == x))[0]; drop[idx[np.argsort(E[idx])[:n]]] = True
        up = int((drop & (E > 0)).sum())
        lifted = (f", {up} of them above threshold, where tighter traps have lifted a deeper bound state" if up else "")
        notes.append(f"deeper bound states leak into the data: {n} deeper bound state(s) below the one closest to "
                     f"threshold.  Their levels, the {n} lowest on every trap frequency ({int(drop.sum())} in all{lifted}), "
                     f"cannot be used and are dropped, since between two adjacent bound states "
                     f"the amplitude changes sign (a pole of K or another singularity, which the series cannot follow).  Check E_cap as well: with {n + 1} bound states the phase shift starts at "
                     f"{180 * (n + 1)} degrees (Levinson) and passes through {'180' if n == 1 else f'180, ..., {180 * n}'} "
                     f"degrees above threshold, where K has a pole that the fit cannot follow; the window must end below "
                     f"the first (typically 10-30 MeV when the shallower state is near threshold)")
    extra = fin & ~drop & (E < Es - 1e-9 * abs(Es))
    if extra.any():
        drop |= extra
        notes.append(f"{int(extra.sum())} level(s) below the level of the bound state closest to threshold on the lowest "
                     f"trap frequency with a bound level are not used: levels rise with omega, so these belong to deeper "
                     f"bound states whose other levels are missing from the table")
    return drop, notes


def _lowest_cal_level(system: System, R, lam, w, solver="auto"):
    """Lowest trapped level (fm^-1) of the calibration SeparableCalibration(R, lam) on trap frequency w (fm^-1)."""
    if SeparableCalibration(R, lam, solver).resolved_solver == "green":
        from .core.separable_green import levels
        poles = np.asarray(background(system, w).E_n_list)
        return levels(system.M_R, system.L, system.alpha_c, w, R, lam, poles, poles[1],
                      rtol=GREEN_RTOL, lowest_only=True)[0]
    inter = SeparableInteraction(M_R=system.M_R, alpha_c=system.alpha_c, omega=float(w), l_ang=system.L, R_range=R)
    return float(np.min(TrappedStateSolver(inter).get_direct_spectrum(lambda_coup=lam, num_states=3, rtol=1e-8,
                                                                    verbose=False)))


def match_calibration(levels, system: System, R: float = 1.0, lam: float = 1.0, margin_MeV=None,
                      lam_min: float = -200.0, verbose: bool = True, *, solver="auto") -> SeparableCalibration:
    """A calibration whose spectrum covers the application's lowest levels, bound states included.

    levels : the application levels, as for fit() ({"omega_MeV", "E_MeV"});  system : System
    R, lam : range (fm) and starting strength of the separable calibration (default: the default calibration)
    margin_MeV : how far below the application's lowest level the calibration's lowest level is placed when lam is
                 tuned (default 0.1 MeV + 2% of |E|);  lam_min : most attractive strength tried
    solver : "auto", "mesh" or "green", as in SeparableCalibration.
    Returns a SeparableCalibration to pass as fit(..., cal=...).

    On each trap frequency the level fit() would use lowest (within |E| <= E_cap; of several levels below threshold
    the shallowest) must lie inside the calibration's coverage, which starts at the calibration's lowest level.  If
    SeparableCalibration(R, lam) already reaches below it on every trap frequency it is returned unchanged; otherwise
    lam is lowered (made more attractive) to reach the targets including the requested margins. The mesh
    route rounds towards attraction to three significant digits. The Green-function solver inverts the secular
    equation at the target energies, retains full strength precision and checks the lowest level on each
    frequency. Matching can fail if a common strength cannot cover the spectrum within the energy window.
    Verify the remaining levels and their separation from poles with calibration_levels()."""
    from scipy.optimize import brentq
    initial = SeparableCalibration(R, lam, solver)
    from .io import _validated_levels
    levels = _validated_levels(levels)
    E = np.asarray(levels["E_MeV"], float); om = merge_omegas(np.asarray(levels["omega_MeV"], float))
    need = {}; deep, _ = deeper_bound_states(E, om)
    for w in np.unique(om):
        e = E[(om == w) & (np.abs(E) <= system.E_cap_MeV) & ~deep]
        if not len(e): continue
        need[float(w)] = float(e.min())                                  # lowest level fit() would use (MeV)
    if not need:
        raise ValueError("match_calibration: no level with |E| <= E_cap")
    if initial.resolved_solver == "green":
        return _green_match(system, initial, need, margin_MeV, lam_min, verbose)
    low = lambda lm, w: _lowest_cal_level(system, R, lm, w / HB, solver) * HB
    short = {w: e for w, e in need.items() if low(lam, w) > e}
    if not short:
        if verbose: print(f"tcf-berw: SeparableCalibration(R={R:g}, lam={lam:g}) already covers the lowest level on every "
                          f"trap frequency", flush=True)
        return initial
    lams = {}
    for w, e in short.items():
        m = (0.1 + 0.02 * abs(e)) if margin_MeV is None else float(margin_MeV)
        target = max(e - m, -0.999 * system.E_cap_MeV)                   # the calibration level must stay in the window
        f = lambda lm: low(lm, w) - target
        hi, lo = lam, min(lam, 0.0) - 0.5                 # widen geometrically towards attraction (a very deep
        while f(lo) > 0:                                  # bound state is neither needed nor resolvable on the mesh)
            if lo <= lam_min:
                raise ValueError(f"match_calibration: even lam = {lo:g} leaves the calibration's lowest level on "
                                 f"omega = {w:g} MeV above {target:.4g} MeV; try a larger range R (now {R:g} fm)")
            hi, lo = lo, max(2.0 * lo, lam_min)
        lams[w] = brentq(f, lo, hi, xtol=1e-6, rtol=1e-6)
    lm = min(lams.values())
    p = 10.0 ** (np.floor(np.log10(abs(lm))) - 2); lm = float(np.floor(lm / p) * p)        # 3 digits, attractive side
    lm = round(lm, 12)
    if verbose:
        w0 = min(need)
        print(f"tcf-berw: calibration tuned to SeparableCalibration(R={R:g}, lam={lm:.4g}): lowest calibration level "
              f"{low(lm, w0):.4g} MeV vs the application's {need[w0]:.4g} MeV at the lowest trap frequency "
              f"({w0:g} MeV); tuned on {len(short)} of {len(need)} trap frequencies", flush=True)
    return dc.replace(initial, lam=lm)


def _green_match(system, initial, need, margin, lam_min, verbose):
    """Invert 1 + lam*S(E) on the lowest branch, then verify one common strength."""
    from .core.separable_green import make_F
    R = initial.R
    lam = initial.lam
    for w, e in need.items():
        omega = w / HB
        p0, p1 = np.asarray(background(system, omega).E_n_list[:2]) * HB
        # For attraction the lowest root is below p0. For repulsion it lies
        # between p0 and p1. On each interval S increases with E.
        if e >= p1 or (e >= p0 and initial.lam < 0):
            continue
        F = make_F(system.M_R, system.L, system.alpha_c, omega, R, initial.lam, GREEN_RTOL)
        if e < p0 and initial.lam < 0 and F(e / HB) <= 0:
            continue
        if e > p0 and initial.lam > 0 and F(e / HB) >= 0:
            continue
        m = 0.1 + 0.02 * abs(e) if margin is None else float(margin)
        target = max(e - m, -0.999 * system.E_cap_MeV)
        if target == p0:
            raise ValueError("The matching target coincides with a background pole. Change margin_MeV.")
        response = make_F(system.M_R, system.L, system.alpha_c, omega, R, 1., GREEN_RTOL)(target / HB) - 1
        if not np.isfinite(response) or response == 0:
            raise ArithmeticError(f"Cannot determine a calibration strength at omega={w:g} MeV.")
        lam = min(lam, -1.0 / response)
        if lam < lam_min:
            raise ValueError(f"Matching at omega={w:g} MeV requires lam={lam:g} below lam_min={lam_min:g}.")
    for w, e in need.items():
        level = _lowest_cal_level(system, R, lam, w / HB, initial.solver) * HB
        if not -system.E_cap_MeV <= level <= e:
            raise ValueError(f"At omega={w:g} MeV the matched level {level:g} MeV does not cover "
                             f"{e:g} MeV inside the fit window. Change R or margin_MeV.")
    if verbose:
        print(f"tcf-berw: matched SeparableCalibration(R={R:g}, lam={lam!r}) on {len(need)} frequencies")
    return dc.replace(initial, lam=float(lam))


def _check_gaps(system, cal, w, energies, alerts=None, *, report=True):
    """Compare the nearest level-pole separation with the solvers' resolution scales."""
    if not len(energies):
        return
    poles = np.asarray(background(system, w).E_n_list)
    near = poles[np.argmin(abs(energies[:, None] - poles), axis=1)]
    gap = abs(energies - near)
    tol = GREEN_RTOL if cal.resolved_solver == "green" else MESH_RTOL
    # Unrefined charged poles are known only to the background mesh tolerance.
    if system.alpha_c:
        tol = np.where(near * HB > system.shoot_max_MeV, max(tol, POLE_RTOL), tol)
    scale = np.maximum(np.maximum(abs(energies), abs(near)), w)
    frac = gap / scale
    i = np.argmin(frac / tol)
    msg = (f"Calibration level at {energies[i]*HB:.12g} MeV, omega={w*HB:g} MeV, "
           f"L={system.L}, R={cal.R:g} fm, lam={cal.lam:g}: pole separation {gap[i]*HB:.3g} MeV. ")
    if np.any(frac <= tol):
        raise ArithmeticError(msg + "Unresolved at the solver tolerance. Check pole accuracy or change R or lam.")
    # A shift at the convergence tolerance would consume at least half
    # the decimal digits of the gap. This is a sensitivity flag, not an error bar.
    if report and np.any(frac < np.sqrt(tol)):
        msg += "The pole can amplify energy errors in U0. Check stability against changes in R or lam."
        if alerts is not None:
            alerts.append(msg)
        warn(msg)


def _roundoff_probe(system, w, ev, u0, kx):
    """Largest relative change in the transfer correction from one step in the energy input of U0."""
    mask = abs(ev) <= system.E_cap_MeV / HB
    above = np.flatnonzero(ev > system.E_cap_MeV / HB)
    if len(above):
        mask[above[0]] = True  # guard point
    if not mask.any():
        return None
    e = ev[mask]
    left = U0(system, np.nextafter(e, -np.inf), w)
    right = U0(system, np.nextafter(e, np.inf), w)
    shift = np.maximum(abs(left-u0[mask]), abs(right-u0[mask]))
    corr = abs(kx[mask] - u0[mask])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(shift == 0, 0., shift / corr)
    i = np.argmax(ratio)
    if ratio[i] > np.sqrt(np.finfo(float).eps):
        return float(ratio[i]), float(e[i]), float(w), float(shift[i])


def _levels_one(system: System, cal: SeparableCalibration, w, alerts=None):
    """Calibration levels, U0 and exact K on one trap frequency w (fm^-1); written to the disk cache."""
    if cal.resolved_solver == "green":
        from .core.separable_green import levels as green_levels
        ev = list(green_levels(system.M_R, system.L, system.alpha_c, float(w), cal.R, cal.lam,
                               background(system, float(w)).E_n_list, 1.1 * system.E_cap_MeV / HB, rtol=GREEN_RTOL))
    else:
        inter = SeparableInteraction(M_R=system.M_R, alpha_c=system.alpha_c, omega=float(w), l_ang=system.L,
                                     R_range=cal.R)
        # certify every state up to 1.1 E_cap (25 = the paper's count, unchanged for E_cap = 40 MeV, omega >= 1 MeV)
        n_st = max(N_STATES, int((1.1 * system.E_cap_MeV / (float(w) * HB) - system.L - 1.5) / 2.0) + 4)
        ev = TrappedStateSolver(inter).get_direct_spectrum(lambda_coup=cal.lam, num_states=n_st, rtol=MESH_RTOL,
                                                           verbose=False)
        ev = [e for e in ev if e < max(E_CAL_MAX_MeV, 1.1 * system.E_cap_MeV) / HB]   # bound states kept
    ev = np.asarray(ev, float)
    # Workers check for unresolved poles. The parent reports warnings when reading the cache.
    _check_gaps(system, cal, w, ev, alerts, report=alerts is not None)
    if cal.precision is not None:
        from .core.neutral_precision import refine
        ev, u0, kx, corr = refine(system, cal, w, ev)
        save_npz(_cal_path(system, cal, w), E=ev, U0=u0, K_exact=kx, refined_corr=corr)
        return ev, u0, kx, corr
    u0 = np.asarray(U0(system, ev, w), float)
    kx = free_K_separable(system, cal, ev)
    if not np.all(np.isfinite(u0)) or not np.all(np.isfinite(kx)):
        raise ArithmeticError(f"Nonfinite calibration data at omega={w*HB:g} MeV. Check R, lam and pole accuracy.")
    save_npz(_cal_path(system, cal, w), E=ev, U0=u0, K_exact=kx)
    return ev, u0, kx, None


def _levels_worker(args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):                       # one BLAS thread per process (no slower for these solves)
        _levels_one(*args)


def calibration_levels(system: System, cal: SeparableCalibration, omegas, n_jobs=1) -> CalibrationData:
    """Trapped levels of the calibration on every trap frequency in `omegas` (fm^-1), with U0 and the exact K.
    Returns CalibrationData.  Each trap frequency is cached on disk (see tcf_berw.background) and reused; missing
    ones are computed n_jobs at a time (one process per trap frequency).

    The mesh solver retains E < max(120 MeV, 1.1 E_cap). The Green-function solver retains
    E < 1.1 E_cap. The solver is selected by cal.solver. Both routes check the distance of each generated level from background poles.
    Check warnings about small gaps and roundoff in K_cal - U0. An unresolved gap raises ArithmeticError."""
    omegas = np.unique(merge_omegas(np.atleast_1d(np.asarray(omegas, float))))
    if cal.precision is not None and system.Z1Z2:
        raise ValueError("Extended calibration precision is available only for neutral systems")
    E_all, w_all, U0_all, K_all, refined = [], [], [], [], []
    new = [float(w) for w in omegas if not os.path.exists(_cal_path(system, cal, w))]; n_new = len(new)
    note = system.Z1Z2 != 0 and n_new > 0 and os.environ.get("TCF_BERW_ADVICE", "1") != "0"
    if note:
        import sys, time
        t0 = time.time()
        par = max(1, min(int(n_jobs), n_new))
        print(f"tcf-berw: computing calibration levels for {n_new} new trap frequencies ("
              f"{par} at a time) ...", file=sys.stderr, flush=True)
    if n_jobs > 1 and n_new > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(int(n_jobs), n_new)) as ex:
            list(ex.map(_levels_worker, [(system, cal, w) for w in new]))
    sensitive = []
    alerts = []
    for w in omegas:
        path = _cal_path(system, cal, w)
        d = load_npz(path) if os.path.exists(path) else None
        if d is not None and (cal.precision is None or "refined_corr" in d):
            ev, u0, kx, corr = d["E"], d["U0"], d["K_exact"], d.get("refined_corr")
            _check_gaps(system, cal, w, ev, alerts)
        else:
            ev, u0, kx, corr = _levels_one(system, cal, w, alerts)
        if corr is not None:
            refined.extend(corr)
        probe = None if corr is not None else _roundoff_probe(system, w, ev, u0, kx)
        if probe is not None:
            sensitive.append(probe)
        E_all += list(ev); w_all += [float(w)] * len(ev); U0_all += list(u0); K_all += list(kx)
    if sensitive:
        ratio, e, w, shift = max(sensitive)
        msg = (f"Calibration subtraction is sensitive to roundoff at {len(sensitive)} of {len(omegas)} trap frequencies. "
             f"At E={e*HB:.12g} MeV, omega={w*HB:g} MeV, moving E by one floating-point step in U0 "
             f"changes U0 by {shift:.3g} fm^(-{2*system.L+1}), {ratio:.3g} times |K_cal - U0|. "
             "Check stability with a different calibration range or strength.")
        alerts.append(msg)
        warn(msg)
    if note:
        print(f"tcf-berw:   calibration levels done in {(time.time() - t0) / 60:.1f} min", file=sys.stderr, flush=True)
    return CalibrationData(E=np.array(E_all), omega=np.array(w_all), U0=np.array(U0_all), K_exact=np.array(K_all),
                           refined_corr=np.array(refined) if cal.precision is not None else None,
                           precision=cal.precision, system=system, interaction=cal, alerts=tuple(alerts))


CAL_VERSION = "interlacing-v4"           # part of the calibration-cache key; change with the calibration level solver


def _cal_path(system: System, cal: SeparableCalibration, omega):
    """Disk cache of one trap frequency's calibration levels, next to the background pole sets.  The key holds everything the levels depend on."""
    from .background import _cache_dir, _key, SOLVER_VERSION
    from .core.coulomb_backend import coulomb_backend_name
    key = (round(float(system.M_R), 12), float(omega).hex(), int(system.L), round(float(system.alpha_c), 12),
           float(cal.R).hex(), float(cal.lam).hex(), float(system.E_cap_MeV).hex(), N_STATES,
           E_CAL_MAX_MeV, cal.resolved_solver, MESH_RTOL, GREEN_RTOL, CAL_VERSION, _key(system, omega)[0], SOLVER_VERSION,
           coulomb_backend_name())
    if cal.precision is not None:
        key += ("neutral-refinement-v1", int(cal.precision), float(system.M_R).hex(), system.pole_count)
    if cal.lam < 0:                  # Distinguish caches that include the bound branch.
        key = key + ("bound states kept", "bound level certified")
    h = hashlib.sha256(repr(key).encode()).hexdigest()[:20]
    return os.path.join(_cache_dir(), f"calib_{h}.npz")


def is_cached(system: System, cal: SeparableCalibration, omega):
    """True if the calibration levels of trap frequency omega (fm^-1) are on disk."""
    return os.path.exists(_cal_path(system, cal, omega))


def merge_omegas(w, rtol=1e-9):
    """Map trap frequencies that agree to relative rtol onto one value (the smallest of each group), so that a table
    assembled from several sources (with omega written at different precision) gives one calibration slice per trap
    frequency.  Exact duplicates are unchanged."""
    w = np.asarray(w, float); u = np.unique(w)
    if len(u) < 2: return w
    rep = u.copy()
    for i in range(1, len(u)):
        if u[i] - rep[i - 1] <= rtol * abs(u[i]): rep[i] = rep[i - 1]
    return rep[np.searchsorted(u, w)]


def _fit_mask(E_sorted, U, system: System, n_min=None):
    """Calibration levels a slice is fitted to: those in the window |Q_E| <= q_max plus the first level above E_cap
    (so the fit, and its coverage, reach E_cap on every trap frequency; the application levels stay below E_cap).

    n_min (cal_levels_min): when the window holds fewer than n_min calibration levels, the slice's window is
    extended upward to its n_min-th level (the application levels still stay below E_cap).  None = no extension.
    Returns (mask, in-window mask, E_top), E_top the upper end of the slice's window (fm^-1)."""
    E_sorted = np.asarray(E_sorted, float)
    fin = np.isfinite(U) & np.isfinite(E_sorted); QE = np.asarray(system.Q_E(E_sorted)); inw = (np.abs(QE) <= system.q_max) & fin
    E_top = system.E_cap_MeV / HB
    if n_min is not None and inw.sum() < n_min:
        cand = np.where(fin & (QE >= -system.q_max))[0]
        if len(cand) >= n_min:
            inw = np.zeros(len(E_sorted), bool); inw[cand[:n_min]] = True; E_top = float(E_sorted[cand[n_min - 1]])
    above = np.where(fin & (E_sorted > E_top) & ~inw)[0]
    m = inw.copy()
    if inw.any() and len(above): m[above[0]] = True
    return m, inw, E_top


def _select_degree(E, U, minimum):
    """Choose the degree on one slice. Keep both endpoints in every training set."""
    n = len(E)
    if np.any(np.diff(E) <= 0):
        raise ValueError("Calibration energies must be distinct within each frequency")
    upper = n - 2
    if minimum >= upper:
        return max(0, upper), {}
    z = 2 * (E - E[0]) / (E[-1] - E[0]) - 1
    design = np.polynomial.chebyshev.chebvander(z, upper)
    indices = np.arange(n)
    scores = {}
    for degree in range(minimum, upper + 1):
        basis = design[:, :degree + 1]
        errors = []
        for j in range(1, n - 1):
            keep = indices != j
            coef, _, rank, _ = np.linalg.lstsq(basis[keep], U[keep], rcond=None)
            if rank < degree + 1:
                break
            errors.append(basis[j] @ coef - U[j])
        if len(errors) != n - 2:
            break  # Higher orders also contain the dependent columns.
        scores[degree] = float(np.mean(np.square(errors)))
    if not scores:
        raise ValueError("No full-rank calibration fit. Check the spacing of the energy levels.")
    return min(scores, key=scores.get), scores


def _check_degree(value):
    if isinstance(value, str) and value in ("auto", "paper"):
        return
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0:
        return
    raise ValueError("cal_degree must be 'auto', 'paper' or a nonnegative integer")


def _paper_minimum(system, cal_degree, cal_min_levels, cal_levels_min):
    if cal_degree != "paper":
        return cal_min_levels
    if cal_levels_min is not None or (cal_min_levels is not None and
                                      min_levels_for(system, cal_min_levels) != system.L + 3):
        raise ValueError("cal_degree='paper' requires L+3 calibration levels without window extension. "
                         "Use cal_degree='auto' to change the window settings.")
    return "L+3"


class SliceFits:
    """Independent Chebyshev fits on the retained trap frequencies.

    degree_used gives the final degrees including the upper guard point.
    cv_scores maps each frequency to its interior prediction mean squared
    errors by degree. An empty mapping denotes a forced or prescribed fit.
    """

    def __init__(self, data: CalibrationData, system: System, n_min=None, min_levels=None, *, fixed=None):
        min_levels = min_levels_for(system, min_levels)
        mu = system.mu
        self.fits = {}
        self.degree_used = {}
        self.E_top = {}
        self.cv_scores = {}
        self.cal_degree = fixed if fixed is not None else "auto"
        for w in np.unique(data.omega):
            idx = np.where(data.omega == w)[0]; idx = idx[np.argsort(data.E[idx])]
            E, U = data.E[idx], data.U_corr[idx]
            m, inw, E_top = _fit_mask(E, U, system, n_min)
            n = int(inw.sum())
            if n < min_levels:
                raise ValueError(f"Insufficient calibration levels at {w * HB:g} MeV")
            xw, Uw = E[m] / float(w), U[m]
            guard = int(m.sum() > n)
            scores = {}
            if fixed is not None:
                upper = max(0, len(xw) - 2)
                if fixed > upper:
                    raise ValueError(f"cal_degree={fixed} at {w * HB:g} MeV requires at least {fixed+2} "
                                     f"levels including the guard, found {len(xw)}. Use auto or more levels.")
                deg = fixed
            elif n >= 2:
                deg, scores = _select_degree(E[m], Uw, mu + guard)
            else:
                # One in-window level supports only a constant or a line to the guard.
                deg = guard
            self.cv_scores[float(w)] = scores
            xi = E[inw] / float(w); x0 = float(np.mean(xi)); xs = float(np.std(xi)) or 1.0; uw = (xw - x0) / xs
            u_cap = (E_top / float(w) - x0) / xs          # the interval ends at E_cap (or the extended window top)
            t_lo = float(uw.min()); t_ptp = float(u_cap - t_lo)
            if t_ptp <= 0:
                t_ptp = float(np.ptp(uw)) or 1.0
            c = np.asarray(chebfit(2.0 * (uw - t_lo) / t_ptp - 1.0, Uw, deg), float)
            self.fits[float(w)] = (x0, xs, t_lo, t_ptp, c, float(xw.min()), float(xw.max()))
            self.degree_used[float(w)] = int(deg); self.E_top[float(w)] = float(E_top)
        self.keys = np.array(sorted(self.fits))

    def _key(self, w):
        j = int(np.argmin(np.abs(self.keys - w)))
        if abs(self.keys[j] - w) > 1e-3 / HB:
            raise CoverageError(f"omega = {w * HB:.4g} MeV has no calibration slice")
        return float(self.keys[j])

    def evaluate(self, E, w):
        x0, xs, t_lo, t_ptp, c, _, _ = self.fits[self._key(w)]
        u = (np.asarray(E, float) / self._key(w) - x0) / xs
        return chebval(2.0 * (u - t_lo) / t_ptp - 1.0, c)

    def covers(self, E, omega):
        E = np.atleast_1d(np.asarray(E, float)); omega = np.atleast_1d(np.asarray(omega, float)); keep = np.zeros(len(E), bool)
        for w in np.unique(omega):
            wk = self._key(w); lo, hi = self.fits[wk][5:]; idx = np.where(np.abs(omega - w) < 1e-12)[0]
            x = E[idx] / wk; pad = 1e-12 * max(abs(hi - lo), 1.0); keep[idx] = (x >= lo - pad) & (x <= hi + pad)
        return keep


@dc.dataclass
class Calibration:
    """A fitted calibration (returned by calibrate).

    system : System;  cal : SeparableCalibration;  data : CalibrationData (the levels used)
    fits   : SliceFits -- per trap frequency, the Chebyshev fit of U_corr(E); U_cal(E, omega) evaluates it
    slices : CalSlices -- the same slices for the calibration-error model (floor, correlation, amplitude)
    dropped_MeV : trap frequencies (MeV) left out for lack of in-window calibration levels (reported by fit)
    cal_levels_min : None, or the minimum calibration levels per slice (windows extended above E_cap to reach it)
    cal_min_levels : required in-window calibration level count per frequency (default L + 3)
    U_cal(E, omega) : U_corr at energies E on trap frequencies omega (both fm^-1, arrays of equal length)."""
    system: System
    cal: SeparableCalibration
    data: CalibrationData
    fits: SliceFits
    slices: CalSlices
    dropped_MeV: tuple = ()          # trap frequencies (MeV) without enough in-window calibration levels
    cal_levels_min: int = None       # None: every slice's window is E <= E_cap
    cal_min_levels: int | None = None

    def __post_init__(self):
        self.cal_min_levels = min_levels_for(self.system, self.cal_min_levels)

    def U_cal(self, E, omega):
        E = np.asarray(E, float); omega = np.asarray(omega, float); out = np.empty(len(E))
        for w in np.unique(omega):
            i = np.where(omega == w)[0]; out[i] = self.fits.evaluate(E[i], w)
        return out

    def covers(self, E, omega):
        return self.fits.covers(E, omega)

    @property
    def extended_MeV(self):
        """Trap frequencies (MeV) whose calibration window was extended above E_cap (cal_levels_min)."""
        cap = self.system.E_cap_MeV / HB
        return tuple(sorted(float(w * HB) for w, t in getattr(self.fits, "E_top", {}).items() if t > cap * (1 + 1e-12)))


def calibrate(system: System, omegas, cal: SeparableCalibration | None = None, data: CalibrationData = None,
              n_jobs=1, cal_levels_min=None, cal_min_levels=None, cal_degree="auto"):
    """Calibration on the trap frequencies `omegas` (fm^-1), generated here or from given levels `data`.

    system : System;  omegas : array of trap frequencies in fm^-1 (MeV / 197.3269804);
    cal    : SeparableCalibration. Defaults to the saved interaction when available, otherwise R = 1 fm, lam = 1.
    data   : CalibrationData from the same interaction, physical system and background pole settings.
    n_jobs : processes for the calibration levels of new trap frequencies (one per trap frequency).
    Returns a reusable Calibration. Frequencies excluded by the acceptance rule
    are recorded in Calibration.dropped_MeV.

    cal_min_levels : Required number of in-window calibration levels per frequency.
        None selects "L+3" as in the principal benchmarks. Set 1 to retain
        frequencies with a single level, or specify another positive integer.
    cal_levels_min : Experimental, off by default. Target count for window extension, at least as large
        as the required count. If extension fails, the original window is tested
        and a warning is issued. The first available point above the final window
        supports interpolation and is excluded from the count. The application
        energy cap remains fixed.

    cal_degree : "auto" selects the degree independently by interior leave-one-level-out
        prediction error. An integer fixes the final degree, including any guard.
        "paper" selects automatic degrees with at least L+3 in-window levels
        and no window extension, as in the principal benchmarks. All modes keep the
        first available point above the final window. Inspect fits.degree_used
        and fits.cv_scores on the returned Calibration for the selected orders.
    """
    if cal is None:
        cal = (data.interaction if data is not None else None) or SeparableCalibration()
    _check_degree(cal_degree)
    cal_min_levels = _paper_minimum(system, cal_degree, cal_min_levels, cal_levels_min)
    n_req = min_levels_for(system, cal_min_levels)
    if cal_levels_min is not None:
        cal_levels_min = _level_count(cal_levels_min, "cal_levels_min")
        if cal_levels_min < n_req:
            raise ValueError(f"cal_levels_min = {cal_levels_min} < {n_req}, the fewest calibration levels of a slice")
    omegas = np.unique(merge_omegas(np.atleast_1d(np.asarray(omegas, float))))
    ds = calibration_levels(system, cal, omegas, n_jobs=n_jobs) if data is None else data
    # Apply the window and acceptance rules independently to each frequency.
    # A supplied spectrum can have gaps at any position in the frequency grid.
    if cal.precision is not None and ds.precision != cal.precision:
        raise ValueError("Supplied calibration data do not have the requested precision. Regenerate the levels.")
    if ds.precision is not None and system.Z1Z2:
        raise ValueError("Refined neutral calibration data cannot be used for a charged system")
    if data is not None:
        ds._check_settings(system, cal)
    count = {}
    incomplete = []
    for w in np.unique(ds.omega):
        i = np.flatnonzero(ds.omega == w)
        i = i[np.argsort(ds.E[i])]
        E, U = ds.E[i], ds.U_corr[i]
        _, in_window, _ = _fit_mask(E, U, system, cal_levels_min)
        count[w] = int(in_window.sum())
        if cal_levels_min is not None and count[w] < cal_levels_min:
            available = np.count_nonzero(np.isfinite(U) & np.isfinite(E) & (system.Q_E(E) >= -system.q_max))
            incomplete.append(f"{w * HB:g} MeV ({available} available)")
    if incomplete:
        warn(f"Cannot extend the calibration window to {cal_levels_min} levels at "
             + ", ".join(incomplete) + f". Applying the minimum of {n_req} to the original window.")
    ok = [w for w, n in count.items() if n >= n_req]
    if not ok:
        raise ValueError(f"No trap frequency has the required {n_req} calibration level(s) in its "
                         f"window (maximum available: {max(count.values(), default=0)}). Supply more "
                         "calibration levels, reduce the trap frequencies or increase the energy cap. "
                         "A smaller cal_min_levels admits sparse slices with less interpolation support.")
    sel = np.isin(ds.omega, ok)
    dropped = tuple(float(w * HB) for w, n in count.items() if n < n_req)
    ds = dc.replace(ds, E=ds.E[sel], omega=ds.omega[sel], U0=ds.U0[sel], K_exact=ds.K_exact[sel],
                    refined_corr=None if ds.refined_corr is None else ds.refined_corr[sel])
    if data is not None and ds.precision is None:
        for w in ok:
            mask = ds.omega == w
            expected = U0(system, ds.E[mask], w)
            # Allow platform rounding differences on reuse. This check does not set solver accuracy.
            if not np.allclose(ds.U0[mask], expected, rtol=1e-11, atol=0.):
                raise ValueError("Supplied U0 does not match the background pole settings. "
                                 "Recalculate U0 at every calibration level.")
    fits = SliceFits(ds, system, cal_levels_min, min_levels=n_req,
                     fixed=None if isinstance(cal_degree, str) else int(cal_degree))
    sl = {}
    for w in np.unique(ds.omega):
        i = np.where(ds.omega == w)[0]; i = i[np.argsort(ds.E[i])]
        m, _, _ = _fit_mask(ds.E[i], ds.U_corr[i], system, cal_levels_min)   # the levels the slice fit uses
        sl[float(w)] = (ds.E[i][m], ds.U_corr[i][m])
    sl = {w: v for w, v in sl.items() if w in fits.degree_used}
    E_top = {w: fits.E_top[w] for w in sl if fits.E_top[w] > system.E_cap_MeV / HB * (1 + 1e-12)} or None
    cs = CalSlices.build(sl, {w: fits.degree_used[w] for w in sl}, system.scale, system.E_cap_MeV / HB, E_top=E_top)
    return Calibration(system=system, cal=cal, data=ds, fits=fits, slices=cs, dropped_MeV=dropped,
                       cal_levels_min=cal_levels_min, cal_min_levels=n_req)
