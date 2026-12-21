"""Convergence in the truncation orders: the full fit repeated at several truncation orders (a_max, b_max).

    scan = tb.truncation_scan(levels, system, truncations=[(15, 6), (20, 7), (25, 9)], n_jobs=5)
    print(scan.report())           # per truncation: the choice, K and band at the probes, largest shift in bands
    scan.converged                 # every truncation within one band of the reference over the whole window
    scan.results[i]                # the full Result of truncation i

Why.  Every term up to the truncation orders is in the fit, regularized, so higher orders should not change K beyond its
band.  They can, when the cross-validation at the higher orders finds a different minimum of its loss.
A scan reports the largest shift across the fitted energy interval.  The background, the calibration and the calibration-error
model are prepared once and shared by all truncations.
"""
from __future__ import annotations

import dataclasses as dc

import numpy as np

from .alerts import warn
from .extract import PROBES_MeV, Result, prepare, solve, with_truncation, _quiet_range

DEFAULT_TRUNCATIONS = ((15, 6), (20, 7), (25, 9))
N_E = 60                                  # energies across the fitted window at which the truncations are compared


@dc.dataclass
class TruncationScan:
    """Result of truncation_scan.
    truncations  : the (a_max, b_max) scanned;  reference : index of the reference truncation;  results : one Result each
    E_MeV     : energies of the comparison (N_E across the fitted window, plus the probe energies inside it)
    K, band   : (n_truncations, n_E) K and band at E_MeV
    shift     : (n_truncations, n_E) |K - K_ref| / max(band_ref, band): the change of K in units of the larger of the two
                bands;  max_shift : its maximum over E per truncation
    converged : every truncation within one band everywhere;  alerts : the truncations that are not"""
    truncations: list
    reference: int
    results: list
    E_MeV: np.ndarray
    K: np.ndarray
    band: np.ndarray
    shift: np.ndarray
    max_shift: np.ndarray
    converged: bool
    alerts: list

    def table(self):
        """One dict per truncation: truncation, n_terms, J, A_step, r, rho, K and band at the probes, max_shift (bands)."""
        out = []
        for i, (L, r) in enumerate(zip(self.truncations, self.results)):
            h = r.hyper
            out.append(dict(truncation=tuple(L), n_terms=(L[0] + 1) * (L[1] + 1), J=h["J"], A_step=h["A_step"], r=h["r"],
                            rho=h["rho"], probes_MeV=list(map(float, r.probes_MeV)), K=list(map(float, r.K_probe)),
                            band=list(map(float, r.band_probe)), max_shift=float(self.max_shift[i]),
                            reference=i == self.reference))
        return out

    def report(self):
        """The table as text."""
        t = self.table(); E = t[0]["probes_MeV"]
        head = (f"{'truncation':>9} {'terms':>5} {'J':>7} {'logA':>5} {'r':>6} {'rho':>7}  "
                + "  ".join(f"K({e:g} MeV) +- band".rjust(30) for e in E) + "  max shift (bands)")
        lines = [head]
        for row in t:
            ks = "  ".join(f"{k:>16.10g} +- {b:9.2e}".rjust(30) for k, b in zip(row["K"], row["band"]))
            tag = "reference" if row["reference"] else f"{row['max_shift']:.2f}"
            lines.append(f"{str(row['truncation']):>9} {row['n_terms']:5d} {row['J']:7.0e} {row['A_step']:5g} {row['r']:6g} "
                         f"{row['rho']:7g}  {ks}  {tag}")
        lines.append("converged: every truncation within one band of the reference (max shift in units of the larger band)"
                     if self.converged else
                     "NOT converged: " + "; ".join(self.alerts))
        return "\n".join(lines)


def truncation_scan(levels, system, truncations=DEFAULT_TRUNCATIONS, *, reference=0, n_jobs=1, grid=None, **prepare_kwargs):
    """Repeat the full fit on several truncations and compare.

    levels, system : as for fit()
    truncations       : any sequence of (a_max, b_max); default ((15, 6), (20, 7), (25, 9)).  Larger truncations cost more
                    
    reference      : index into truncations of the truncation the others are compared with (default the first)
    n_jobs, grid   : as for fit();  prepare_kwargs: the other arguments of fit() that set up the problem (cal,
                     calibration, method, cal_levels_min, cal_min_levels, floor, ell_MeV, kappa)
    Returns a TruncationScan.  The comparison runs over N_E energies across the fitted window, in units of the larger of
    the two bands (reference and truncation); a truncation that moves K by more than one band anywhere is reported in
    .alerts and with a TCFBERWWarning."""
    truncations = [tuple(int(x) for x in L) for L in truncations]
    if len(truncations) < 2: raise ValueError("truncation_scan needs at least two truncations")
    if not 0 <= int(reference) < len(truncations): raise ValueError(f"reference must index truncations (0..{len(truncations) - 1})")
    for k in ("order", "truncation", "quick_J"):
        if k in prepare_kwargs: raise ValueError(f"{k} is not an argument of truncation_scan (full fits on the given truncations)")
    advice = prepare_kwargs.pop("advice", None)
    base = prepare(levels, system, n_jobs=n_jobs, truncation=truncations[0], **prepare_kwargs)
    results = [solve(base if i == 0 else with_truncation(base, L), grid=grid, n_jobs=n_jobs) for i, L in enumerate(truncations)]
    ref = results[int(reference)]; lo, hi = ref.free.E_range_MeV
    E = np.unique(np.concatenate([np.linspace(lo, hi, N_E), [e for e in PROBES_MeV if lo <= e <= hi]]))
    with _quiet_range():
        K = np.array([r.free.K(E) for r in results]); band = np.array([r.free.band(E) for r in results])
    shift = np.abs(K - K[int(reference)]) / np.maximum(band, band[int(reference)]); mx = shift.max(axis=1)
    alerts = [f"truncation {truncations[i]} moves K by {mx[i]:.1f} bands (at {E[int(np.argmax(shift[i]))]:.3g} MeV)"
              for i in range(len(truncations)) if i != int(reference) and mx[i] > 1.0]
    if alerts:
        warn("truncation scan: " + "; ".join(alerts) + ".  The cross-validation of the larger truncation may have found a "
             "different minimum; inspect tb.plot_cv on both results before using K")
    return TruncationScan(truncations=truncations, reference=int(reference), results=results, E_MeV=E, K=K, band=band,
                       shift=shift, max_shift=mx, converged=not alerts, alerts=alerts)
