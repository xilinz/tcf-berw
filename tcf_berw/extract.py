"""The one procedure: trapped levels in, free-space K out.

    res = fit(levels, system)        # levels: table with columns omega_MeV, E_MeV (one partial wave)

prepare(): background U0 at every level; separable calibration on the same trap frequencies; response
R = U0 + U_cal = K_raw (in fm^-(2L+1); s = 1); calibration-error model (floor, ell, kappa) from the calibration alone; the terms up to the truncation orders.
solve(): regularized least squares on all terms up to the truncation orders; the noise level J and the prior widths (A, r, rho) chosen
together by leave-one-trap-frequency-out cross-validation on a fixed grid; K_free = the fit at that choice; band =
delete-one-trap-frequency jackknife with the choice redone, near the full-data choice, in every replicate.  See docs/PROCEDURE.md.
"""
from __future__ import annotations

import dataclasses as dc
from concurrent.futures import ProcessPoolExecutor
from functools import wraps

import numpy as np
from threadpoolctl import threadpool_limits

from .background import U0
from .calibration import Calibration, SeparableCalibration, calibrate
from .core.Constants import hbarc as HB
from .kfunc import delta_from_K
from .kmodel import FreeK, build as build_free
from .protocol import calerr as CE
from .protocol import fit as PF
from .system import System
from .alerts import warn

MIN_SLICES = 3                      # trap frequencies the separation needs (two leave no trap power determinable)
MIN_SLICES_FULL = MIN_SLICES + 2    # full fit: a jackknife sample leaves one out, its cross-validation fold another
PROBES_MeV = (10.0, 20.0, 30.0)     # energies at which K and the band are reported


@dc.dataclass
class Problem:
    """The assembled fit problem (returned by prepare, consumed by solve / quick_solve).  Natural units (fm^-1).

    system : System;  E, omega : the n levels used and their trap frequencies (fm^-1)
    R      : (n,) response K_raw = U0 + U_cal at the levels (fm^-(2L+1); system.scale = 1)
    G, D0  : calibration-error model: correlated nuisance G (n x r) and uncorrelated floor D0 (n,), in units of s^2
    F      : (n, p) design matrix of the terms T_a(t_E) q^b, terms = list of (a, b), a <= a_max, b <= b_max (truncation, default 15, 6);
             b = 0 columns are the free-space K, b >= 1 the trap contamination (q = omega^2 in scheme units)
    g      : rows of the b = 0 terms at the probe energies (10, 20, 30 MeV);  tmap : Q_E -> t_E in [-1, 1]
    hyper  : settings determined from the data (see Result.hyper);  calibration : the Calibration used"""
    system: System
    E: np.ndarray
    omega: np.ndarray
    R: np.ndarray                    # K_raw / s at the levels
    G: np.ndarray                    # calibration-error nuisance (n x r)
    D0: np.ndarray                   # calibration uncorrelated floor (n,)
    F: np.ndarray                    # design matrix
    terms: list
    g: np.ndarray                    # probe rows
    tmap: object
    hyper: dict
    calibration: Calibration


@dc.dataclass
class Result:
    """What fit() returns.  K in fm^-(2L+1), energies in MeV, phase shifts in degrees.

    Use:  res.K_free(E), res.band(E), res.phase_deg(E), res.free.phase_band_deg(E) at any E (MeV; outside the
    fitted window with a warning), res.level_by_level(), res.benchmark(K_true), tb.save_result(res, prefix).

    Attributes
    ----------
    system      : the System
    free        : FreeK -- the extracted K(E) as a fitted expansion (evaluate, band, phase, save; tcf_berw.kmodel)
    J           : noise level chosen (relative to the median |K_raw|); quick fit: the fixed value used
    probes_MeV  : (10, 20, 30) MeV;  K_probe, band_probe : K and its uncertainty there (band = delete-one-trap-frequency
                  jackknife, choice redone near the full-data choice);  post_probe : posterior sd of the regularized fit (a diagnostic,
                  not part of the band).  NaN uncertainty for a quick fit
    levels      : per level used (arrays): E_MeV, omega_MeV, K_raw (= U0 + U_corr, what the level implies if the trap
                  contamination is ignored), fit_free (fitted free-space part), fit_trap (fitted contamination),
                  residual (K_raw - fit)
    curve       : 400-point grid from the lowest level used to E_cap: E_MeV, K_free, band, post_sd
    hyper       : settings determined from the data, and notes --
                  floor           uncorrelated floor of the calibration error (relative)
                  ell_MeV, kappa  correlation length (MeV) and amplitude of the calibration-error nuisance
                  ell_MeV_ext, kappa_ext  the same for the calibration slices extended by cal_levels_min (present only
                                  then): those slices have their own energy interval, so their calibration errors get
                                  their own (ell, kappa) and are not correlated with the common-window slices
                  nuisance_rank   number of nuisance directions;  n_levels, n_slices: levels and trap frequencies used
                  t_range         Q_E interval mapped onto the Chebyshev variable t_E in [-1, 1] (from threshold, or from the lowest bound-state level
                                  used, to E_cap)
                  truncation      truncation orders (a_max, b_max) of the terms T_a(t_E) q^b
                  J, A, A_step, r, rho  the cross-validated choice: noise level, prior widths sigma_ab = A r^a rho^b
                                  (A_step = log10(A / A_seed) on the grid), with cv_loss, n_cv_evals, on_edge
                  n_reselected    jackknife replicates whose re-chosen (J, A, r, rho) differs from the full-data choice
                  alerts          list of notes: dropped levels or trap frequencies, untested inputs, edge choices
                  quick           (quick fit only) order N, orders_scanned, J, order_sensitivity
    selection   : the full fit's Selection (choice, evaluated grid points, replicates; tcf_berw.protocol.fit); None for
                  a quick fit.  tb.cv_table(res) / tb.plot_cv(res) show it
    calibration : the Calibration used (reuse it: fit(..., calibration=res.calibration)); None with the calibration-free method"""
    system: System
    J: float
    hyper: dict                      # settings determined from the data and alerts (see the class docstring)
    probes_MeV: np.ndarray           # probe energies (MeV)
    K_probe: np.ndarray              # K_free at the probes (fm^-(2L+1))
    band_probe: np.ndarray           # jackknife band at the probes
    post_probe: np.ndarray           # posterior sd at the probes (diagnostic)
    levels: dict                     # per level: E_MeV, omega_MeV, K_raw, fit_free, fit_trap, residual
    curve: dict                      # dense E_MeV grid: K_free, band, post_sd (exact values, for saving)
    selection: PF.Selection          # the cross-validated choice and the jackknife (None for a quick fit)
    calibration: Calibration         # the calibration used
    free: FreeK = None               # the extracted K(E) as a fitted expansion (see tcf_berw.kmodel)

    def K_free(self, E_MeV):
        """Extracted free-space K(E), fm^-(2L+1), evaluated at energies E in MeV."""
        return self.free.K(E_MeV)

    def band(self, E_MeV):
        """Quoted uncertainty of K(E): the delete-one-trap-frequency jackknife (choice redone near the full-data choice)."""
        return self.free.band(E_MeV)

    def phase_deg(self, E_MeV, K=None):
        return self.free.phase_deg(E_MeV, K)

    def level_by_level(self):
        """The level-by-level BERW analysis, i.e. with the trap contamination ignored: at every level used, its raw
        K (U0 + U_corr) and the phase shift (deg) that K would imply, next to the extracted free-space values.
        The difference is the trap contamination this fit removes."""
        E = np.asarray(self.levels["E_MeV"], float); Kraw = np.asarray(self.levels["K_raw"], float)
        return dict(E_MeV=E, omega_MeV=np.asarray(self.levels["omega_MeV"], float), K_raw=Kraw,
                    phase_raw_deg=self._phase_pos(E, Kraw), K_free=self.K_free(E), phase_free_deg=self._phase_pos(E))

    def _phase_pos(self, E, K=None):
        """Phase shift at E > 0, NaN (without a warning) at bound-state rows E <= 0 of the tables."""
        E = np.asarray(E, float); out = np.full(E.shape, np.nan); m = E > 0
        if m.any(): out[m] = self.phase_deg(E[m], None if K is None else np.asarray(K, float)[m])
        return out

    def benchmark(self, K_true_probe):
        """Truth at the probe energies (fm^-(2L+1)) -> relative error, error/band, phase error (deg)."""
        Kt = np.asarray(K_true_probe, float); err = np.abs(self.K_probe - Kt)
        dph = self.phase_deg(self.probes_MeV, self.K_probe) - self.phase_deg(self.probes_MeV, Kt)
        return dict(rel_err=err / np.abs(Kt), err_over_band=err / self.band_probe,
                    phase_err_deg=np.abs((dph + 90) % 180 - 90))


METHODS = (FREE, BASED) = ("calibration-free", "calibration-based")
BERW_EPS = 1e-15                     # rounding floor of the calibration-free response (relative); far below the J grid


def resolve_method(system: System, method=None, cal=None, calibration=None, cal_levels_min=None, floor=None,
                   ell_MeV=None, kappa=None, cal_min_levels=None, cal_degree=None):
    """'calibration-free' or 'calibration-based'.

    Charged system (Z1Z2 != 0): only 'calibration-based' exists (the BERW function has no Coulomb counterpart).
    Neutral system: 'calibration-free' by default (the exact BERW function); 'calibration-based' on request.  A
    calibration input (cal, calibration, cal_levels_min, or the calibration-error overrides floor, ell_MeV, kappa) is
    accepted only with the calibration-based method; for a neutral system it must then be requested explicitly."""
    if method is not None and method not in METHODS:
        raise ValueError(f"method must be None or one of {METHODS}, got {method!r}")
    given = [k for k, v in dict(cal=cal, calibration=calibration, cal_levels_min=cal_levels_min, floor=floor,
                                ell_MeV=ell_MeV, kappa=kappa, cal_min_levels=cal_min_levels, cal_degree=cal_degree).items() if v is not None]
    if cal_degree == "paper":
        from .calibration import _paper_minimum
        _paper_minimum(system, cal_degree, cal_min_levels, cal_levels_min)
        if method == FREE:
            raise ValueError("cal_degree='paper' requires the calibration-based method")
        return BASED
    if system.Z1Z2:
        if method == FREE:
            raise ValueError("method='calibration-free' needs a neutral system (Z1Z2 = 0): the BERW function has no "
                             "Coulomb counterpart, so a charged system uses the calibration-based method (the default)")
        return BASED
    if method == BASED:
        return BASED
    if given:
        raise ValueError(f"{', '.join(given)} given for a neutral system, whose default method is calibration-free "
                         f"(no calibration): pass method='calibration-based' (--method calibration-based) to use it, "
                         f"or remove {', '.join(given)}")
    return FREE


def _berw_inputs(system: System, E_all, w_all, deep, alerts):
    """Levels, response and (empty) calibration-error model of the calibration-free method (neutral):
    R = U_BERW(E, omega) / s at every level in the window (bound states included, only the one closest to threshold;
    see calibration.deeper_bound_states).  The response is exact, so the calibration-error model has rank 0 and the
    diagonal floor is the rounding of R; the noise level J carries any other error."""
    inwin = np.isfinite(E_all) & (np.abs(np.asarray(system.Q_E(E_all), float)) <= system.q_max)
    rng = lambda m: f"{E_all[m].min() * HB:.4g}-{E_all[m].max() * HB:.4g} MeV"
    out = ~inwin & ~deep & np.isfinite(E_all)
    if out.any():
        alerts.append(f"{int(out.sum())} levels ({rng(out)}) outside the window |E| <= "
                      f"{system.E_cap_MeV:g} MeV dropped")
    E, om = E_all[inwin], w_all[inwin]
    if len(E) == 0:
        raise ValueError("no level lies inside the window (see the alerts: " + "; ".join(alerts) + ")")
    if len(np.unique(om)) < MIN_SLICES:
        raise ValueError(f"{len(np.unique(om))} trap frequencies in the window; separating the trap contamination from "
                         f"K needs at least {MIN_SLICES}.  " + "; ".join(alerts))
    beyond = [x for x in PROBES_MeV if x > E.max() * HB * (1 + 1e-12)]
    if beyond:
        alerts.append(f"probe energies {', '.join(f'{x:g}' for x in beyond)} MeV lie above the highest level used "
                      f"({E.max() * HB:.4g} MeV): K_probe / band_probe there are extrapolated (the band does not cover "
                      f"extrapolation)")
    from .core.poles import exact_U_BERW
    R = np.asarray(exact_U_BERW(E, om, system.M_R, system.L), float) / system.scale
    if not np.all(np.isfinite(R)):
        raise ValueError("the BERW function is not finite at some levels (a level on an oscillator level of the "
                         "non-interacting trap?)")
    G = np.zeros((len(E), 0)); D0 = (BERW_EPS * np.abs(R)) ** 2 + (BERW_EPS * float(np.median(np.abs(R)))) ** 2
    return E, om, R, G, D0


def check_truncation(truncation=None):
    """(a_max, b_max) of the terms T_a(t_E) q^b: the default (PF.LAT_A, PF.LAT_B) = (15, 6) when None.
    a_max >= 2 and b_max >= 1 are needed for the five unregularised starting terms (PF.SEED)."""
    if truncation is None:
        return (PF.LAT_A, PF.LAT_B)
    try:
        a, b = (int(x) for x in truncation)
    except (TypeError, ValueError):
        raise ValueError(f"truncation must be a pair (a_max, b_max) of integers, got {truncation!r}") from None
    if a < 2 or b < 1 or (a, b) != tuple(truncation):
        raise ValueError(f"truncation = {tuple(truncation)}: need integers a_max >= 2 and b_max >= 1 (default (15, 6))")
    return (a, b)


def _single_threaded(function):
    """Limit numerical libraries while keeping warning frames inside the package."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        with threadpool_limits(limits=1):
            return function(*args, **kwargs)
    return wrapped


@_single_threaded
def prepare(levels, system: System, *, cal: SeparableCalibration = None, calibration=None,
            floor=None, ell_MeV=None, kappa=None, n_jobs=1, cal_levels_min=None, method=None,
            truncation=None, cal_min_levels=None, cal_degree=None) -> Problem:
    """First half of fit(): background U0 at every level, the calibration (generated on the same trap frequencies
    unless given), the response R = K_raw, the calibration-error model and the terms up to the truncation orders (truncation: see fit).  Levels outside the
    window, or on trap frequencies without a calibration slice, are dropped and reported in hyper['alerts'].
    Arguments as for fit(); n_jobs also runs the one-time parts (missing charged pole sets, calibration levels of new
    trap frequencies) one trap frequency per process.  Returns a Problem; solve() or quick_solve() finishes the fit.
    With the calibration-free method (the default for a neutral system, see fit) the response is the exact BERW
    function instead: no background, no calibration, no calibration error."""
    from .calibration import _paper_minimum, merge_omegas
    from .io import _validated_levels
    levels = _validated_levels(levels, duplicates=True)
    cal_min_levels = _paper_minimum(system, cal_degree, cal_min_levels, cal_levels_min)
    lat = check_truncation(truncation)
    E_all = np.asarray(levels["E_MeV"], float) / HB
    w_all = merge_omegas(np.asarray(levels["omega_MeV"], float)) / HB    # trap frequencies equal to 1e-9 -> one slice
    alerts = []
    if cal_degree is not None:
        from .calibration import _check_degree
        _check_degree(cal_degree)
        if calibration is not None:
            raise ValueError("An existing calibration already specifies its degrees. Omit cal_degree.")
    route = resolve_method(system, method, cal, calibration, cal_levels_min, floor, ell_MeV, kappa, cal_min_levels, cal_degree)
    if route == BASED and cal is None:
        cal = SeparableCalibration()
    if not system.E_cap_MeV > 0.0:
        raise ValueError(f"E_cap_MeV must be positive, got {system.E_cap_MeV:g}")
    if calibration is not None:
        source = calibration.system
        differences = []
        for field in ("L", "M_R", "Z1Z2", "E_cap_MeV"):
            actual, expected = getattr(source, field), getattr(system, field)
            # Accept equivalent natural-unit and MeV mass representations.
            same = np.isclose(actual, expected, rtol=1e-12, atol=0.0) if field == "M_R" else actual == expected
            if not same:
                differences.append(f"{field}={actual!r} (expected {expected!r})")
        if differences:
            raise ValueError("calibration system does not match the fit system: " + ", ".join(differences))
    if system.E_cap_MeV != 40.0:
        alerts.append(f"E_cap = {system.E_cap_MeV:g} MeV: the method was validated at E_cap = 40 MeV -- check the "
                      f"result against a known case")
    if route == BASED and system.L > 4:
        alerts.append(f"L = {system.L} is outside the benchmark range L <= 4. "
                      "Check numerical convergence and compare with a known case.")
    # early check, before the one-time costs: a calibration slice needs cal_min_levels calibration levels below E_cap, and the
    # application's own level count per trap frequency is a close proxy for the calibration's
    in_cap = np.abs(E_all * HB) <= system.E_cap_MeV
    from .calibration import min_levels_for as _cml
    if calibration is not None:
        if cal_min_levels is not None and _cml(system, cal_min_levels) != calibration.cal_min_levels:
            raise ValueError("cal_min_levels conflicts with the prepared calibration. "
                             "Omit the option or rebuild the calibration with this minimum.")
        if cal_levels_min is not None and cal_levels_min != calibration.cal_levels_min:
            raise ValueError("cal_levels_min conflicts with the prepared calibration. "
                             "Omit the option or rebuild the calibration with this extension target.")
    n_req = _cml(system, cal_min_levels if calibration is None else calibration.cal_min_levels)
    rich = [w for w in np.unique(w_all) if np.sum(in_cap & (w_all == w)) >= n_req]
    if route == BASED and len(rich) < MIN_SLICES and calibration is None and cal_levels_min is None:
        warn(f"only {len(rich)} of {len(np.unique(w_all))} trap frequencies carry {n_req} level(s) below "
             f"E_cap = {system.E_cap_MeV:g} MeV; the calibration needs as many on each trap frequency, so most will "
             f"probably be dropped and the fit needs at least {MIN_SLICES}.  Raise E_cap_MeV or add lower trap "
             "frequencies. Lowering cal_min_levels admits slices with less interpolation support.")
    # bound states: only the one closest to threshold (branch counting, see calibration.deeper_bound_states).  Between
    # two adjacent bound states the amplitude changes sign (a pole of K or another singularity), which the
    # expansion interval must not contain.
    from .calibration import deeper_bound_states
    deep, notes = deeper_bound_states(E_all, w_all); alerts += notes
    for m in notes: warn(m)                        # shown before the one-time costs, and kept in hyper['alerts']
    E_all = np.where(deep, np.nan, E_all)          # removed from every selection below
    negw = (E_all < 0) & in_cap
    negw = negw & ~deep
    if route == BASED and negw.any() and calibration is None and cal.lam >= 0:
        wl = np.unique(w_all[negw]) * HB
        msg = (f"the levels include {int(negw.sum())} bound states (E < 0; {E_all[negw].min() * HB:.4g} MeV at the lowest, "
               f"on trap frequencies {wl.min():.4g}-{wl.max():.4g} MeV).  The calibration "
               f"SeparableCalibration(R={cal.R:g}, lam={cal.lam:g}) is not attractive and has no level below threshold, "
               f"so these levels lie outside its coverage and will be dropped (the fit then uses E > 0 only).  To use "
               f"them, give an attractive calibration whose lowest level on each of these trap frequencies lies at or "
               f"below the application's: cal = tb.match_calibration(levels, system) tunes lam for you; or set your own "
               f"cal = tb.SeparableCalibration(R, lam) (lam < 0), or calibration = tb.calibrate(..., data=...)")
        warn(msg); alerts.append(msg)
    from .background import precompute
    precompute(system, np.unique(w_all), n_jobs=n_jobs)      # missing charged pole sets, n_jobs at a time
    if route == FREE:
        E, om, R, G, D0 = _berw_inputs(system, E_all, w_all, deep, alerts)
        calibration, floor, ell_MeV, kappa = None, None, None, None
        ext_hyper = {}
    else:
        if calibration is None:
            calibration = calibrate(system, np.unique(w_all), cal, n_jobs=n_jobs, cal_levels_min=cal_levels_min,
                                    cal_min_levels=cal_min_levels,
                                    cal_degree="auto" if cal_degree is None else cal_degree)
        if (calibration.system.pole_count, calibration.system.shoot_max_MeV) != (system.pole_count, system.shoot_max_MeV):
            raise ValueError("Calibration and application must use the same background pole settings")
        alerts.extend(calibration.data.alerts)
        cw_keys = np.array(sorted(calibration.slices.sl))          # snap omegas to the calibration's slice keys
        j = np.argmin(np.abs(w_all[:, None] - cw_keys[None, :]), axis=1)
        close = np.abs(cw_keys[j] / w_all - 1) < 1e-9; w_all = np.where(close, cw_keys[j], w_all)
        if (~close).any():
            nw = len(np.unique(w_all[~close])); msg = (f"{int((~close).sum())} levels on {nw} of {len(np.unique(w_all))} trap "
                                                      f"frequencies dropped: no calibration slice")
            if getattr(calibration, "dropped_MeV", ()):
                n_req = calibration.cal_min_levels
                msg += (f". Each calibration window requires at least {n_req} level(s). "
                        "To relax this requirement, rebuild with a smaller cal_min_levels. "
                        "Excluded calibration frequencies (MeV): "
                        + ", ".join(f"{w:g}" for w in calibration.dropped_MeV))
            alerts.append(msg)
        ext = [w for w in getattr(calibration, "extended_MeV", ()) if np.any(np.abs(w_all * HB - w) < 1e-6 * w)]
        if ext:
            msg = (f"calibration windows extended above E_cap = {system.E_cap_MeV:g} MeV on {len(ext)} trap frequencies "
                   f"({min(ext):.4g}-{max(ext):.4g} MeV; cal_levels_min = {calibration.cal_levels_min}).  Experimental extended windows "
                   f"form a separate covariance group. Check sensitivity to the window extension and to the lowest "
                   f"trap frequency. Using only large frequencies can make the extrapolation to zero unreliable.")
            warn(msg); alerts.append(msg)
        inwin = close & np.isfinite(E_all) & (np.abs(np.asarray(system.Q_E(E_all), float)) <= system.q_max)
        keep = inwin.copy(); keep[keep] = calibration.covers(E_all[keep], w_all[keep])
        rng = lambda m: f"{E_all[m].min() * HB:.4g}-{E_all[m].max() * HB:.4g} MeV"
        if (close & ~inwin & ~deep).any():
            m = close & ~inwin & ~deep
            alerts.append(f"{int(m.sum())} levels ({rng(m)}) outside the window |E| <= "
                          f"{system.E_cap_MeV:g} MeV dropped")
        if (inwin & ~keep).any():
            m = inwin & ~keep; fs = calibration.fits
            hi_cal = np.array([fs.fits[fs._key(w)][6] * fs._key(w) for w in w_all[m]])     # highest calibration level
            up = np.zeros(len(E_all), bool); up[np.where(m)[0]] = E_all[m] > hi_cal
            bnd = m & ~up & (E_all < 0)
            for sel, where in ((m & ~up & ~bnd, "below the lowest calibration level"),
                               (up, "above the highest calibration level")):
                if sel.any():
                    msg = (f"{int(sel.sum())} levels ({rng(sel)}) inside the window but {where} on their trap "
                           f"frequency (outside the calibration coverage) dropped"
                           + ("; the calibration is not attractive enough for these data: cal = "
                              "tb.match_calibration(levels, system) gives a calibration reaching below them"
                              if where.startswith("below") else ""))
                    alerts.append(msg)
                    if where.startswith("below"):
                        warn(msg)
            if bnd.any():
                wl = np.unique(w_all[bnd]) * HB
                msg = (f"{int(bnd.sum())} bound-state levels ({rng(bnd)}, trap frequencies {wl.min():.4g}-"
                       f"{wl.max():.4g} MeV) lie below the lowest calibration level of their trap frequency and "
                       f"were dropped (outside the calibration coverage).  To use them, give a calibration with a "
                       f"deeper level there: cal = tb.match_calibration(levels, system), or your own "
                       f"cal = tb.SeparableCalibration(R, lam) with more attractive lam")
                alerts.append(msg); warn(msg)
        E, om = E_all[keep], w_all[keep]
        if len(E) == 0:
            raise ValueError("no level lies inside the window and the calibration coverage (see the alerts: "
                             + "; ".join(alerts) + ")")
        if len(np.unique(om)) < MIN_SLICES:
            raise ValueError(f"{len(np.unique(om))} trap frequencies left after the drops; separating the trap "
                             f"contamination from K needs at least {MIN_SLICES} (with n of them the fit can remove trap powers "
                             f"up to omega^(2(n-2))).  " + "; ".join(alerts) + ".  Raise E_cap_MeV or add lower trap frequencies")
        beyond = [x for x in PROBES_MeV if x > E.max() * HB * (1 + 1e-12)]
        if beyond:
            alerts.append(f"probe energies {', '.join(f'{x:g}' for x in beyond)} MeV lie above the highest level used "
                          f"({E.max() * HB:.4g} MeV): K_probe / band_probe there are extrapolated (the band does not cover "
                          f"extrapolation)")
        u0 = np.concatenate([U0(system, E[om == w], w) for w in np.unique(om)])
        order = np.concatenate([np.where(om == w)[0] for w in np.unique(om)]); u0_ = np.empty_like(u0); u0_[order] = u0
        R = (u0_ + calibration.U_cal(E, om)) / system.scale
        cs = calibration.slices
        if floor is None:
            floor, _ = CE.precision_floor(cs)
            if floor is None:
                floor = CE.floor_upper_bound(cs); alerts.append("Insufficient calibration points to resolve the noise floor. The fit uses an estimated upper bound.")
        # one (ell, kappa) per group of calibration slices: the common interval, and the slices extended by
        # cal_levels_min (own energy interval each, not correlated with the common ones; calerr module docstring)
        ells, kaps = {g: ell_MeV for g in cs.groups}, {g: kappa for g in cs.groups}
        if ell_MeV is None or kappa is None:
            hg = CE.cross_omega_fit_groups(cs, floor)
            if hg is None:
                raise ValueError("no calibration slice has more levels than its fit degree + 1: the calibration-error "
                                 "model cannot be fitted (supply ell_MeV and kappa, or a calibration with more levels)")
            for g, h in hg.items():
                ells[g] = h["ell_MeV"] if ell_MeV is None else ell_MeV
                kaps[g] = max(1.0, h["kappa_ML"]) if kappa is None else kappa
                if g == 1 and kappa is None and not h.get("borrowed") and h.get("at_kappa_limit"):
                    msg = (f"Extended calibration windows reached the upper kappa grid limit "
                           f"({kaps[g]:g}). The uncertainty may be underestimated. "
                           "Compare with cal_levels_min=None and include lower trap frequencies.")
                    warn(msg)
                    alerts.append(msg)
                if h.get("borrowed"):
                    alerts.append(f"no {'extended' if g else 'common-window'} calibration slice has a residual: its "
                                  f"calibration-error correlation length and amplitude are taken from the other slices")
        G, D0 = CE.nuisance(cs, E, om, ells, kaps, floor)
        g0 = 0 if 0 in ells else 1
        ell_MeV, kappa = ells[g0], kaps[g0]
        ext_hyper = dict(ell_MeV_ext=ells[1], kappa_ext=kaps[1]) if (1 in ells and g0 == 0) else {}
    QE = np.asarray(system.Q_E(E), float); Qom = np.array([float(system.Q_om(float(w))) for w in om])
    t_lo = float(min(0.0, QE.min())); q = Qom / (float(np.max(np.abs(Qom))) or 1.0)   # trap variable scaled to O(1)
    t_hi = float(system.q_max)                   # the Chebyshev interval of E runs from min(0, lowest level) to E_cap
    tmap = lambda Q: 2.0 * (np.asarray(Q, float) - t_lo) / (t_hi - t_lo) - 1.0
    terms, F, g = _design(system, E, om, tmap, lat)
    if calibration is not None:
        fits = calibration.fits
        from .pole_check import screen
        check, messages = screen(system, calibration, E, om, G, D0)
        for message in messages:
            warn(message)
            alerts.append(message)
        if calibration.data.precision is not None:
            ext_hyper["calibration_precision"] = int(calibration.data.precision)
        ext_hyper.update(pole_check=check, cal_degree=fits.cal_degree,
                         calibration_degrees=[dict(omega_MeV=float(w * HB), degree=int(d),
                                                   candidates=len(fits.cv_scores[w]))
                                              for w, d in sorted(fits.degree_used.items())])
    hyper = dict(method=route, truncation=list(lat), floor=floor, ell_MeV=ell_MeV, kappa=kappa, nuisance_rank=G.shape[1], n_levels=int(len(E)),
                 n_slices=int(len(np.unique(om))), alerts=alerts, t_range=[float(t_lo), float(t_hi)], **ext_hyper)
    return Problem(system=system, E=E, omega=om, R=R, G=G, D0=D0, F=F, terms=terms, g=g, tmap=tmap, hyper=hyper,
                   calibration=calibration)


def _design(system, E, om, tmap, lat):
    """Terms, design matrix and probe rows of the truncation lat = (a_max, b_max) at the levels (E, om)."""
    QE = np.asarray(system.Q_E(E), float); Qom = np.array([float(system.Q_om(float(w))) for w in om])
    q = Qom / (float(np.max(np.abs(Qom))) or 1.0)                      # trap variable scaled to O(1)
    terms, F = PF.lattice(tmap(QE), q, *lat)
    g = PF.probe_rows(terms, tmap(system.Q_E(np.asarray(PROBES_MeV, float) / HB)))
    return terms, F, g


def with_truncation(p: Problem, truncation) -> Problem:
    """The same prepared Problem (levels, response, calibration-error model) on another truncation (a_max, b_max);
    the one-time parts are not recomputed."""
    lat = check_truncation(truncation)
    terms, F, g = _design(p.system, p.E, p.omega, p.tmap, lat)
    return dc.replace(p, F=F, terms=terms, g=g, hyper=dict(p.hyper, truncation=list(lat), alerts=list(p.hyper["alerts"])))


def solve(p: Problem, *, grid=None, n_jobs=1) -> Result:
    """Full fit of a prepared Problem (second half of fit()): cross-validated choice of (J, A, r, rho) on the grid
    (default tcf_berw.protocol.fit.Grid()), the regularized fit there, and the jackknife with the choice redone.
    n_jobs processes, one BLAS thread each; the result does not depend on n_jobs.  Returns a Result."""
    # One BLAS thread per process: the fit performs many small factorisations, for which a multi-threaded BLAS in each
    # of n_jobs processes oversubscribes the cores.
    with threadpool_limits(1):
        return _solve(p, grid=grid, n_jobs=n_jobs)


def _solve(p: Problem, *, grid=None, n_jobs=1) -> Result:
    n_om = len(np.unique(p.omega)); few = None
    if n_om < MIN_SLICES_FULL:
        few = (f"only {n_om} trap frequencies in the fit: each jackknife sample leaves one out and each of its "
               f"cross-validation folds another, so these fits keep fewer than the {MIN_SLICES} that separating K from "
               f"the trap contamination needs, and the band is not reliable (at least {MIN_SLICES_FULL} are needed).  "
               f"The quick fit, fit(..., order='auto'), gives the central value; to keep more trap frequencies see "
               f"the other alerts")
        warn(few)
    grid = PF.Grid() if grid is None else grid
    args = (p.G, p.D0, p.F, p.R, p.omega, p.terms, grid)
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs, initializer=PF._init_worker, initargs=(args,)) as ex:
            sel = PF.select_and_jackknife(*args, mapper=ex.map)
    else:
        sel = PF.select_and_jackknife(*args)
    sc = p.system.scale
    hyper = dict(p.hyper, alerts=list(p.hyper["alerts"]) + ([few] if few else []))
    names = dict(J=("noise level J", sel.J), A=("prior amplitude A", sel.A), r=("energy decay rate r", sel.r),
                 rho=("trap decay rate rho", sel.rho))
    edge = [k for k, v in sel.on_edge.items() if v]
    if edge:
        hyper["alerts"].append("cross-validated choice at the edge of its grid: " + ", ".join(
            f"{names[k][0]} = {names[k][1]:.3g}" for k in edge) + " (see tb.cv_table(res))")
    hyper.update(J=sel.J, A=sel.A, A_step=sel.A_step, r=sel.r, rho=sel.rho, cv_loss=sel.loss,
                 n_cv_evals=len(sel.evaluated), on_edge=sel.on_edge, n_reselected=sel.n_reselected)
    free = build_free(p.system, p.terms, p.hyper["t_range"], (p.E.min() * HB, p.E.max() * HB), sc, sel)
    b0 = np.array([t[1] == 0 for t in p.terms]); c = sel.c
    lv = dict(E_MeV=p.E * HB, omega_MeV=p.omega * HB, K_raw=p.R * sc, fit_free=(p.F[:, b0] @ c[b0]) * sc,
              fit_trap=(p.F[:, ~b0] @ c[~b0]) * sc)
    lv["residual"] = lv["K_raw"] - (p.F @ c) * sc
    probes = np.asarray(PROBES_MeV, float); Eg = np.linspace(p.E.min() * HB, p.system.E_cap_MeV, 400)
    with _quiet_range():                             # probes / curve may lie past the highest level on purpose
        Kp, bp, pp = free.K(probes), free.band(probes), free.post_sd(probes)
        curve = dict(E_MeV=Eg, K_free=free.K(Eg), band=free.band(Eg), post_sd=free.post_sd(Eg))
    return Result(system=p.system, J=sel.J, hyper=hyper, probes_MeV=probes, K_probe=Kp, band_probe=bp, post_probe=pp,
                  levels=lv, curve=curve, selection=sel, calibration=p.calibration, free=free)


def _quiet_range():
    import warnings
    from .alerts import ExtrapolationWarning
    cm = warnings.catch_warnings(); cm.__enter__(); warnings.simplefilter("ignore", ExtrapolationWarning)
    return _Exit(cm)


class _Exit:
    def __init__(self, cm): self.cm = cm
    def __enter__(self): return self
    def __exit__(self, *a): self.cm.__exit__(*a); return False


QUICK_J = 1e-10                      # noise level of the quick fit


def _quick_terms(p: Problem, N):
    b_cap = PF.max_determinable_trap_order(p.hyper["n_slices"])
    return [i for i, t in enumerate(p.terms) if t[0] + 2 * t[1] <= N and t[1] <= b_cap]


def _quick_scan(p: Problem, J, E_chk):
    """K at E_chk for every truncation a + 2b <= N, N = 4, 6, ... (while terms <= levels / 2)."""
    X, y = PF.whiten(p.G, PF.white(p.D0, p.R, J), p.F, p.R)
    g = PF.probe_rows(p.terms, p.tmap(p.system.Q_E(np.asarray(E_chk, float) / HB)))
    out = []
    previous = None
    for N in range(4, 2 * p.hyper.get("truncation", [PF.LAT_A])[0] + 1, 2):
        keep = _quick_terms(p, N)
        if len(keep) > len(y) // 2: break
        if keep != previous:
            c, *_ = np.linalg.lstsq(X[:, keep], y, rcond=None)
            cf = np.zeros(len(p.terms))
            cf[keep] = c
            prediction = (g @ cf) * p.system.scale
            previous = keep
        out.append((N, cf, prediction))
    return out


@_single_threaded
def quick_solve(p: Problem, order="auto", J=QUICK_J) -> Result:
    """Quick fit: one weighted least-squares fit on the truncation a + 2b <= N (E^a omega^(2b) terms; b below the number
    of trap frequencies), noise level J, the calibration-error nuisance eliminated exactly as in the full fit.  No
    regularization, no cross-validation, no jackknife -- the central value only, in seconds.

    order="auto": N where K (at 7 energies across the window) changes least from the previous distinct basis.
    hyper['quick'] reports order_sensitivity = the larger K change to the neighbouring distinct bases, or None
    when there is only one basis. This is a rough indicator, not an uncertainty band.  With fewer than ~12 trap
    frequencies the quick fit can be far less accurate than the full fit, whose regularization matters there."""
    lo, hi = p.E.min() * HB, p.E.max() * HB; E_chk = np.linspace(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo), 7)
    scan = _quick_scan(p, J, E_chk)
    if not scan: raise ValueError(f"too few levels ({len(p.E)}) for a quick fit")
    Ns = [entry[0] for entry in scan]
    distinct = [entry for j, entry in enumerate(scan) if j == 0 or entry[1] is not scan[j - 1][1]]

    def relative_change(current, previous):
        # The symmetric denominator stays defined at zero crossings.
        scale = np.maximum(np.abs(current), np.abs(previous))
        return float(np.max(np.divide(np.abs(current - previous), scale,
                                      out=np.zeros_like(scale), where=scale != 0)))

    change = [relative_change(right[2], left[2]) for left, right in zip(distinct, distinct[1:])]
    if order == "auto":
        i = 1 + int(np.argmin(change)) if change else 0
        N, cf, _ = distinct[i]
    else:
        if int(order) not in Ns:
            raise ValueError(f"order {order}: choose an even N in {Ns} (terms a + 2b <= N; more would exceed half the levels)")
        N, cf, _ = scan[Ns.index(int(order))]
        i = next(j for j, entry in enumerate(distinct) if entry[1] is cf)
    nbr = change[max(0, i - 1):i + 1]
    sens = float(max(nbr)) if nbr else None
    B = [j for j, t in enumerate(p.terms) if t[1] == 0 and j in set(_quick_terms(p, N))]
    sc = p.system.scale; na = len(B)
    free = FreeK(system=p.system, a=np.array([p.terms[j][0] for j in B], int), t_range=tuple(p.hyper["t_range"]),
                 E_range_MeV=(float(lo), float(hi)), scale=float(sc),
                 c=cf[B], C=np.zeros((na, na)), cj=np.zeros((0, na)), quick=True)
    probes = np.asarray(PROBES_MeV, float)
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore"); Kp = free.K(probes)
    b0 = np.array([t[1] == 0 for t in p.terms])
    lv = dict(E_MeV=p.E * HB, omega_MeV=p.omega * HB, K_raw=p.R * sc, fit_free=(p.F[:, b0] @ cf[b0]) * sc,
              fit_trap=(p.F[:, ~b0] @ cf[~b0]) * sc)
    lv["residual"] = lv["K_raw"] - (p.F @ cf) * sc
    note = f"quick fit (order N = {N}): central value only, no uncertainty band"
    if p.hyper["n_slices"] < 12: note += f"; only {p.hyper['n_slices']} trap frequencies -- run the full fit"
    hyper = dict(p.hyper, alerts=list(p.hyper["alerts"]) + [note],
                 quick=dict(order=N, orders_scanned=Ns, distinct_orders=[entry[0] for entry in distinct],
                            J=J, order_sensitivity=sens))
    Eg = np.linspace(lo, p.system.E_cap_MeV, 400); nan = np.full(len(Eg), np.nan)
    with _quiet_range(): Kg = free.K(Eg)
    return Result(system=p.system, J=J, hyper=hyper, probes_MeV=probes, K_probe=Kp,
                  band_probe=np.full(len(probes), np.nan), post_probe=np.full(len(probes), np.nan), levels=lv,
                  curve=dict(E_MeV=Eg, K_free=Kg, band=nan, post_sd=nan), selection=None,
                  calibration=p.calibration, free=free)


# ----------------------------------------------------------------------------------------------- cost estimate
def estimate(levels, system: System, *, n_jobs=1, cal: SeparableCalibration = None, order=None,
             calibration=None, method=None):
    """Rough cost of fit() before running it; nothing is computed.

    levels : the level table (omega_MeV, E_MeV) as for fit();  system : the System;  n_jobs, cal, order, calibration :
    as for fit() (a quick fit, order != None, costs seconds after the one-time parts; a given calibration costs nothing,
    but its background pole sets are still needed and counted).
    Returns a dict:  n_omega, n_levels (in the window), uncached_background (trap frequencies in MeV whose charged
    background pole sets are not on disk), uncached_calibration (same for the calibration levels), and the
    estimated minutes as (low, high) for background_min, calibration_min, fit_min (the extraction) and total_min.
    Calibrated on measured runs with one BLAS thread per process (L = 0-4, Z1Z2 = 2-8, reduced masses
    469-750 MeV): charged background 3-8 min per new trap frequency below 2 MeV, 1.5-5 min above (1.6-7.1 min
    measured), in parallel n_jobs at a time at 60-100% efficiency but never below the slowest single set (12 sets on
    12 processes: 7.1 min); charged calibration 30-50 s per new trap frequency, neutral calibration < 1 s, divided by
    ~1 + (n_jobs - 1)/2 in parallel (measured 2.6x at n_jobs = 5); the extraction 0.5-2.5 min with n_jobs = 5
    (11 to 77 trap frequencies; no further gain beyond ~5 processes), about three times that serial.  Expect a factor
    ~2 either way."""
    from .background import is_cached as bg_cached
    from .calibration import is_cached as cal_cached
    from .calibration import merge_omegas
    from .io import _validated_levels
    levels = _validated_levels(levels)
    w = np.unique(merge_omegas(np.asarray(levels["omega_MeV"], float))); E = np.asarray(levels["E_MeV"], float)
    n_lv = int((np.abs(E) <= system.E_cap_MeV).sum()); charged = bool(system.Z1Z2)
    unc_bg = [float(x) for x in w if not bg_cached(system, x / HB)]
    route = resolve_method(system, method, cal, calibration)
    cal = SeparableCalibration() if cal is None else cal
    unc_cal = ([] if (calibration is not None or route == FREE)
               else [float(x) for x in w if not cal_cached(system, cal, x / HB)])
    # one trap frequency per process; measured speed-up ~1 + (p - 1)/2 (10 charged frequencies, n_jobs = 5: 2.6x),
    # limited by the slowest frequency in each round and by memory bandwidth
    sp = lambda n: 1.0 + 0.5 * (max(1, min(int(n_jobs), n)) - 1)
    pb, pc = sp(len(unc_bg)), sp(len(unc_cal))
    lo = [1.5 if x >= 2 else 3.0 for x in unc_bg]; hi = [5.0 if x >= 2 else 8.0 for x in unc_bg]
    pp = max(1, min(int(n_jobs), len(unc_bg)))
    bg = (max(sum(lo) / pp, max(lo, default=0.0)),
          max(sum(hi) / (0.6 * pp if pp > 1 else 1.0), max(hi, default=0.0)))
    per = (0.5, 1.0) if charged else (0.005, 0.02)                        # minutes per uncached calibration frequency
    calib = (per[0] * len(unc_cal) / pc, per[1] * len(unc_cal) / pc)
    # full fit: the cross-validation evaluates every grid point on up to 12 folds, the jackknife 81 neighbours on every
    # trap frequency; each fit costs ~ (levels + terms) terms^2.  Measured (40 paper systems, truncation 15 x 6):
    # 1.6e-10 s per unit with 5 or 13 processes (no gain beyond ~5), ~3x that serial.
    nw = len(w); n_terms = (PF.LAT_A + 1) * (PF.LAT_B + 1); n_grid = int(np.prod(PF.Grid().dims))
    units = (n_grid * min(PF.MAX_HELD, nw) + 81 * nw * min(PF.MAX_HELD, max(nw - 1, 1))) * (n_lv + n_terms) * n_terms ** 2
    t_fit = 1.6e-10 * units * 3.0 / min(3.0, 1.0 + 0.5 * (max(1, int(n_jobs)) - 1))
    fit_lo, fit_hi = 0.7 * t_fit, 1.5 * t_fit                              # seconds
    if order is not None: fit_lo, fit_hi = 1.0, 10.0                     # quick fit: setup + one scan of orders
    r = lambda v: round(v, 1)
    return dict(n_omega=len(w), n_levels=n_lv, uncached_background=unc_bg, uncached_calibration=unc_cal,
                background_min=(r(bg[0]), r(bg[1])), calibration_min=(r(calib[0]), r(calib[1])),
                fit_min=(r(fit_lo / 60), r(fit_hi / 60)),
                total_min=(r(bg[0] + calib[0] + fit_lo / 60), r(bg[1] + calib[1] + fit_hi / 60)))


ADVICE_MIN = 1.0                     # print the cost estimate before fits whose upper estimate exceeds this (minutes)


def _advise(levels, system, n_jobs, cal, order=None, calibration=None, method=None):
    import os, sys
    if os.environ.get("TCF_BERW_ADVICE", "1") == "0": return
    e = estimate(levels, system, n_jobs=n_jobs, cal=cal, order=order, calibration=calibration, method=method)
    if e["total_min"][1] <= ADVICE_MIN: return
    kind = "full fit" if order is None else f"quick fit (order={order})"
    t = lambda lo, hi: f"{lo / 60:.1f}-{hi / 60:.1f} h" if hi >= 90 else f"{lo:g}-{hi:g} min"
    lines = [f"tcf-berw: {kind} estimated at {t(*e['total_min'])} "
             f"({e['n_omega']} trap frequencies, {e['n_levels']} levels, n_jobs={n_jobs})"]
    where = os.environ.get("TCF_BERW_POLE_CACHE", "~/.cache/tcf_berw/poles")
    if e["uncached_background"]:
        lines.append(f"  - background pole sets for {len(e['uncached_background'])} new trap frequencies: "
                     f"{t(*e['background_min'])}, once (cached in {where})")
    if e["calibration_min"][1] >= 1.0:
        lines.append(f"  - calibration levels for {len(e['uncached_calibration'])} new trap frequencies: "
                     f"{t(*e['calibration_min'])}, once (cached in {where})")
    lines.append(f"  - extraction: {e['fit_min'][0]:g}-{e['fit_min'][1]:g} min")
    if e["uncached_background"]:
        lines.append("  If these pole sets were computed before, point TCF_BERW_POLE_CACHE at that directory.")
    if order is None:
        lines.append("  For an exploratory fit without uncertainties, use order='auto' (--order auto).")
    lines.append("  Silence with fit(..., advice=False) or TCF_BERW_ADVICE=0.")
    print("\n".join(lines), file=sys.stderr, flush=True)

def fit(levels, system: System, *, cal: SeparableCalibration = None, calibration=None,
        grid=None, n_jobs=1, floor=None, ell_MeV=None, kappa=None, order=None, quick_J=QUICK_J,
        advice=True, cal_levels_min=None, method=None, truncation=None, cal_min_levels=None, cal_degree=None) -> Result:
    """Free-space K(E) of one partial wave from trapped levels, with the trap contamination removed.

    Parameters
    ----------
    levels      : mapping with arrays omega_MeV (trap frequency in MeV) and E_MeV (relative-motion energy of
                  each level, MeV), e.g. tb.read_levels("levels.csv").  All levels of one channel (one L, below other
                  thresholds, with the centre-of-mass energy removed). Provide at least three
                  distinct trap frequencies after selection. Frequencies equal to relative
                  tolerance 1e-9 are merged. Fewer than five frequencies yield an unreliable
                  jackknife band. The smallest benchmark used six.
                  Use |E| <= system.E_cap_MeV. Only the shallowest bound branch is retained.
                  For multiple bound states include all low-lying levels at each frequency.
                  A calibration-based extraction requires coverage of the levels used.
                  The quoted band assumes negligible errors in the input energies.
    system      : System (partial wave, reduced mass, charges, window)
    method      : None (default), "calibration-free" or "calibration-based".  How the long-range part of the
                  quantization condition is supplied.  A charged system has one method, calibration-based: the
                  background pole sum plus the separable calibration.  A neutral system uses the calibration-free
                  method by default: the exact BERW function of the trap -- no background, no calibration, no
                  calibration error; the trap contamination is still removed by the fit.  The fit reports that
                  method="calibration-based" is available (the route used for the main neutral benchmarks).  Calibration inputs (cal, calibration, cal_levels_min, cal_min_levels, cal_degree, floor, ell_MeV, kappa) need the
                  calibration-based method; for neutral systems specify method="calibration-based" or use the paper preset.
    cal         : SeparableCalibration used to generate the calibration (default: finite-range, R = 1 fm, lam = +1,
                  repulsive); tb.match_calibration(levels, system) returns one that covers the lowest levels
    calibration : An existing Calibration, e.g. res.calibration or the result of tb.calibrate(...).
                  Omit cal_min_levels and cal_levels_min when reusing a calibration.
                  Conflicting values raise ValueError. Rebuild the calibration to change either setting.
    cal_degree  : "auto" (default) selects each calibration degree by interior cross-validation.
                  An integer fixes the final degree. "paper" selects the calibration-based
                  method, automatic degrees and a minimum of L+3 levels with no extension.
                  Use the corresponding benchmark inputs to reproduce a specific case.
                  Omit cal_degree when reusing a calibration.
    cal_min_levels : Minimum in-window calibration levels per frequency (default "L+3").
                  Use 1 to allow a single level or specify another positive integer.
                  A prepared calibration retains its own minimum.
    cal_levels_min : Experimental, off by default. Target count for extending the calibration window
                  before applying cal_min_levels. If extension fails, the original
                  window is tested and a warning is issued. The extra interpolation
                  point is excluded from the count. See docs/CAL_WINDOW_STUDY.md.
    truncation  : truncation orders (a_max, b_max) of the terms T_a(t_E) q^b (q ~ omega^2) of the expansion; default
                  (15, 6). All terms enter the fit. The five seed coefficients have no prior.
                  The other coefficients have prior widths A r^a rho^b. Check the stability of K at higher
                  orders using tb.truncation_scan, for example with (15, 6), (20, 7) and (25, 9).
                  Different orders may select different minima of the cross-validation loss.
                  Result.hyper['truncation'] records the value used.
    grid        : the grid of (J, log10 A/A_seed, r, rho) searched by the cross-validation (tcf_berw.protocol.fit.Grid;
                  default Grid()); a choice on an edge of it is reported in hyper['alerts']
    n_jobs      : processes (one BLAS thread each) for the cross-validation and the jackknife of the full fit, and
                  for the one-time parts: missing charged pole sets and calibration levels, one trap frequency each.
                  The result does not depend on n_jobs
    floor, ell_MeV, kappa : override the calibration-error model (diagnostics only; default: from the calibration)
    order       : None -> full fit (cross-validated regularization, jackknife band; minutes).  "auto" or an even N -> quick fit
                  (truncation a + 2b <= N, central value only, seconds once background and calibration exist;
                  see quick_solve)
    quick_J     : noise level of the quick fit (relative to median |K_raw|; default 1e-10).
                  Levels are weighted by D0 + (quick_J median|K_raw|)^2; 0 keeps the calibration floor alone.
    advice      : before a fit (full or quick) expected to take more than 1 min, print the estimate (see estimate())
                  and suggestions; progress lines are printed while new pole sets are computed.  Both are silenced by
                  advice=False (the estimate) or TCF_BERW_ADVICE=0 (both)

    Returns a Result.  Untested inputs (L > 4, E_cap != 40 MeV, extrapolation) produce TCFBERWWarning / alerts, not
    errors.  One-time costs for a charged system: background and calibration per new trap frequency (cached)."""
    route = resolve_method(system, method, cal, calibration, cal_levels_min, floor, ell_MeV, kappa, cal_min_levels, cal_degree)
    if advice:
        _advise(levels, system, n_jobs, cal, order=order, calibration=calibration, method=route)
    p = prepare(levels, system, cal=cal, calibration=calibration, floor=floor, ell_MeV=ell_MeV, kappa=kappa,
                n_jobs=n_jobs, cal_levels_min=cal_levels_min, method=method, truncation=truncation,
                cal_min_levels=cal_min_levels, cal_degree=cal_degree)
    if order is not None:
        return quick_solve(p, order, J=quick_J)
    return solve(p, grid=grid, n_jobs=n_jobs)
