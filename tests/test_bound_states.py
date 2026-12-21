"""Bound states (levels below threshold) are data, not filtered (2026-09-30): the solvers return them, the calibration
keeps its own, fit() uses the shallowest one per trap frequency when the calibration covers it, and alerts otherwise."""
import warnings
import numpy as np
import pytest
import tcf_berw as tb
from tcf_berw.calibration import merge_omegas, _lowest_cal_level
from tcf_berw.core.Constants import hbarc as HB

M_R = 4.758193725444


def test_merge_omegas():
    w = np.array([1.0000000020270923, 1.0000000020270941, 2.0, 2.0, 1.5])
    m = merge_omegas(w)
    assert len(np.unique(m)) == 3 and m[0] == m[1] == 1.0000000020270923 and np.all(m[2:] == w[2:])


def test_solver_returns_bound_state():
    """The neutral Woods-Saxon s wave of the paper has one bound state (-13.44 MeV at hbar omega = 1 MeV)."""
    ev = tb.solvers.trapped_levels(tb.solvers.WoodsSaxon(), tb.System(L=0, M_R=M_R), 1.0, E_max_MeV=5.0)
    assert np.sum(ev < 0) == 1 and abs(ev[0] + 13.4397) < 1e-3 and ev[1] > 0


def test_green_solver_finds_level_below_threshold():
    """The Green's-function level solver (short calibration ranges) finds the level below threshold of an attractive
    calibration, and agrees with the mesh diagonalisation at a range both can do."""
    from tcf_berw.background import background
    from tcf_berw.core.separable_green import levels
    s = tb.System(L=0, M_R=M_R); w = 2.0 / HB; R, lam = 0.6, -6.0
    ev = levels(s.M_R, 0, 0.0, w, R, lam, background(s, w).E_n_list, 10.0 / HB)
    assert ev[0] < 0
    assert abs(ev[0] - _lowest_cal_level(s, R, lam, w)) < 1e-6 * abs(ev[0])


def test_match_calibration_covers_bound_state():
    s = tb.System(L=0, M_R=M_R); inter = tb.solvers.WoodsSaxon()
    lv = tb.solvers.level_table(inter, s, [1.0, 2.0, 4.0])
    cal = tb.match_calibration(lv, s, verbose=False)
    assert cal.lam < 0
    for w in (1.0, 2.0, 4.0):
        e_app = np.asarray(lv["E_MeV"])[np.asarray(lv["omega_MeV"]) == w].min()
        assert e_app < 0 and _lowest_cal_level(s, cal.R, cal.lam, w / HB) * HB <= e_app


def test_default_calibration_alerts_bound_state():
    """With the repulsive default calibration a bound state cannot be covered: fit() says so before the one-time
    costs and points to match_calibration; the level is dropped, the rest of the fit proceeds."""
    s = tb.System(L=0, M_R=M_R)
    lv = tb.solvers.level_table(tb.solvers.WoodsSaxon(), s, [1.0, 1.5, 2.0, 3.0])
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        p = tb.prepare(lv, s, method="calibration-based", cal_min_levels="L+3")
    msgs = [str(w.message) for w in W]
    assert any("bound states" in m and "match_calibration" in m for m in msgs)
    assert p.E.min() > 0 and any("bound-state levels" in a for a in p.hyper["alerts"])


def test_only_bound_state_closest_to_threshold_used():
    """Two bound states (Woods-Saxon, R = 3 fm, V0 = 50 MeV: -30.3 and -0.79 MeV at hbar omega = 1 MeV).  The trap
    lifts the shallow one above threshold at larger omega while the deep one stays below; the deep branch must be
    left out on EVERY trap frequency (by count, not by sign), or K's pole between the two would enter the interval."""
    s = tb.System(L=0, M_R=M_R); ws = tb.solvers.WoodsSaxon(V0=50.0, R=3.0)
    lv = tb.solvers.level_table(ws, s, [1.0, 1.5, 2.0, 3.0])
    E, om = np.asarray(lv["E_MeV"]), np.asarray(lv["omega_MeV"])
    assert np.sum((om == 3.0) & (E < 0)) == 1                     # at 3 MeV only the deep level is negative
    cal = tb.match_calibration(lv, s, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = tb.prepare(lv, s, cal=cal, method="calibration-based", cal_min_levels="L+3")
    assert any("deeper bound state" in a for a in p.hyper["alerts"])
    assert p.E.min() * HB > -1.0                                  # nothing of the deep branch (-30 MeV) is used
    shallow1 = E[(om == 1.0) & (E < 0)].max()
    assert abs(p.E.min() * HB - shallow1) < 1e-9                  # the interval starts at the shallow bound level
    lowest3 = np.sort(E[om == 3.0])[1]                            # 3 MeV: the shallow branch, now above threshold
    assert np.any(np.abs(p.E[np.abs(p.omega * HB - 3.0) < 1e-9] * HB - lowest3) < 1e-9)


def test_deeper_level_missing_at_lowest_omega():
    """A deep level present on a higher trap frequency but missing on the lowest one is still recognised: levels rise
    with omega, so a level below the shallow bound level of the lowest trap frequency belongs to a deeper state."""
    from tcf_berw.calibration import deeper_bound_states
    om = np.array([1.0, 1.0, 2.0, 2.0, 2.0]); E = np.array([-0.8, 2.0, -29.8, -0.5, 1.0])
    drop, notes = deeper_bound_states(E, om)
    assert drop.tolist() == [False, False, True, False, False] and notes


def test_deeper_state_lifted_above_threshold_reported():
    """A deeper bound state lifted above threshold by a tight trap is still recognised (by count) and reported."""
    from tcf_berw.calibration import deeper_bound_states
    om = np.array([1.0, 1.0, 1.0, 40.0, 40.0, 40.0]); E = np.array([-30.0, -0.8, 2.0, 1.5, 60.0, 130.0])
    drop, notes = deeper_bound_states(E, om)
    assert drop.tolist() == [True, False, False, True, False, False]
    assert "leak into the data" in notes[0] and "1 of them above threshold" in notes[0]
