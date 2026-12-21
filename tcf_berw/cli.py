"""tcf-berw fit levels.csv --L 0 --mass 469.45 [--Z1Z2 8] [--Ecap 40] [--method calibration-free|calibration-based]
               [--Rcal 1.0 --lam 1.0 | --match-cal] [--cal-levels-min n] [--jobs 5] [--out results/fit]
               [--scan 15x6 20x7 25x9]   (truncation convergence check: one full fit per truncation)"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _cml(v):
    """--cal-min-levels: None, 'L+3', or an int."""
    return v if v is None or not str(v).strip().lstrip('-').isdigit() else int(v)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tcf-berw", description="Free-space K from trapped levels (one partial wave).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="extract K(E), band and phase shift from a level table")
    f.add_argument("levels", help="CSV with columns omega_MeV, E_MeV")
    f.add_argument("--L", type=int, required=True, help="orbital angular momentum (nonnegative integer)")
    f.add_argument("--mass", type=float, required=True, help="reduced mass mu c^2 in MeV")
    f.add_argument("--Z1Z2", type=float, default=0.0, help="charge product (default 0 for neutral systems)")
    f.add_argument("--pole-count", type=int, default=151, help="background poles per frequency")
    f.add_argument("--shoot-max-MeV", type=float, default=150., help="charged shooting limit in MeV")
    f.add_argument("--Ecap", type=float, default=40.0, help="fit window: levels |E| <= Ecap (MeV); validated at 40")
    f.add_argument("--method", choices=("calibration-free", "calibration-based"), default=None,
                   help="neutral systems: calibration-free (default; the exact BERW function) or calibration-based "
                        "(background + separable calibration; required with --Rcal, --lam, --cal-solver, --match-cal, "
                        "--cal-levels-min, --cal-min-levels, --cal-degree auto or N).  Charged systems: calibration-based only")
    f.add_argument("--Rcal", type=float, default=None, help="calibration range (fm); default 1 (validated for L=0-4)")
    f.add_argument("--cal-solver", choices=("auto", "mesh", "green"), default=None,
                   help="calibration spectrum solver (default auto). Compare mesh and green at fixed R and lam")
    f.add_argument("--lam", type=float, default=None, help="calibration strength (default 1)")
    f.add_argument("--match-cal", action="store_true", help="adjust the calibration strength to cover the lowest retained "
                   "application level at each frequency")
    f.add_argument("--cal-degree", type=lambda v: int(v) if v.isdecimal() else v, metavar="auto|paper|N",
                   help="auto selects a degree per frequency. Use N for a fixed degree or paper for calibration-based fitting with auto and at least L+3 levels")
    f.add_argument("--cal-min-levels", default=None, help="minimum number of levels in each final calibration window "
                   "(default L+3). Set 1 to allow a single in-window level.")
    f.add_argument("--cal-levels-min", type=int, default=None, help="experimental: extend the calibration window of trap frequencies "
                   "with fewer calibration levels below Ecap upward to this many levels (default: off)")
    f.add_argument("--truncation", type=int, nargs=2, default=None, metavar=("A", "B"),
                   help="basis terms T_a(t_E) q^b with a <= A, b <= B (default 15 6)")
    f.add_argument("--scan", nargs="+", default=None, metavar="AxB",
                   help="truncation scan: repeat the full fit on these truncations (e.g. 15x6 20x7 25x9; the first is the "
                        "reference) and report whether K is converged within its band")
    f.add_argument("--jobs", type=int, default=1, help="processes for the cross-validation and the jackknife (and the one-time parts)")
    f.add_argument("--order", default=None, help="quick fit: 'auto' or an even N (terms a + 2b <= N); central value only")
    f.add_argument("--quickJ", type=float, default=1e-10, help="noise level of the quick fit (default 1e-10; 0 = calibration floor only)")
    f.add_argument("--estimate", action="store_true", help="print the estimated cost of the fit (full, or quick with --order) and exit")
    f.add_argument("--no-advice", action="store_true", help="do not print the cost estimate before a long fit")
    f.add_argument("--out", default="tcf_berw_fit",
                   help="output file prefix (parent directories are created as needed)")
    a = ap.parse_args(argv)
    try:
        _run(a)
    except (ValueError, OSError, ArithmeticError) as exc:
        f.error(str(exc))


def _run(a):
    from .io import _json_ready
    from .extract import resolve_method, check_truncation
    from .calibration import _check_degree, min_levels_for
    from . import System, SeparableCalibration, fit, read_levels, save_result, match_calibration
    system = System.from_mass(a.L, a.mass, a.Z1Z2, E_cap_MeV=a.Ecap,
                              pole_count=a.pole_count, shoot_max_MeV=a.shoot_max_MeV)
    levels = read_levels(a.levels)
    if a.jobs < 1:
        raise ValueError("--jobs must be positive")
    if a.scan and (a.order is not None or a.truncation or a.estimate):
        raise ValueError("--scan cannot be combined with --order, --truncation or --estimate")
    order = a.order
    if order not in (None, "auto"):
        if not order.isdecimal() or int(order) < 4 or int(order) % 2:
            raise ValueError("--order requires auto or an even integer of at least 4")
        order = int(order)
    check_truncation(a.truncation)
    _check_degree("auto" if a.cal_degree is None else a.cal_degree)
    required = min_levels_for(system, _cml(a.cal_min_levels))
    if a.cal_levels_min is not None and a.cal_levels_min < required:
        raise ValueError(f"--cal-levels-min must be at least {required} for this calibration minimum")
    if a.scan:
        lats = [tuple(int(x) for x in t.lower().split("x")) for t in a.scan]
        for pair in lats:
            check_truncation(pair)
    cal = None
    if a.Rcal is not None or a.lam is not None or a.match_cal or a.cal_solver is not None:
        R = a.Rcal if a.Rcal is not None else 1.0
        lam = a.lam if a.lam is not None else 1.0
        cal = SeparableCalibration(R=R, lam=lam, solver=a.cal_solver or "auto")
    method = resolve_method(system, a.method, cal, cal_levels_min=a.cal_levels_min,
                            cal_min_levels=_cml(a.cal_min_levels), cal_degree=a.cal_degree)
    if a.estimate:
        from . import estimate
        e = estimate(levels, system, n_jobs=a.jobs, cal=cal, order=order, method=method)
        print(json.dumps(_json_ready(dict(e, method=method)), indent=1, allow_nan=False))
        return
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.match_cal:
        cal = match_calibration(levels, system, R=R, lam=lam, verbose=False, solver=cal.solver)
    if a.scan:
        from . import truncation_scan
        sc = truncation_scan(levels, system, lats, n_jobs=a.jobs, cal=cal, cal_levels_min=a.cal_levels_min,
                             cal_min_levels=_cml(a.cal_min_levels), cal_degree=a.cal_degree, method=method)
        for L, r in zip(lats, sc.results): save_result(r, f"{a.out}_a{L[0]}b{L[1]}")
        print(sc.report()); return
    res = fit(levels, system, cal=cal, n_jobs=a.jobs, order=order, quick_J=a.quickJ, advice=not a.no_advice,
              cal_levels_min=a.cal_levels_min, method=method, truncation=a.truncation,
              cal_min_levels=_cml(a.cal_min_levels), cal_degree=a.cal_degree)
    s = save_result(res, a.out)
    summary = {k: s[k] for k in ("J", "probes_MeV", "K", "band", "phase_deg")}
    summary.update(method=method, alerts=res.hyper["alerts"])
    print(json.dumps(_json_ready(summary), indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
