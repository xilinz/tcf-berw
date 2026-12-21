"""The calibration-free method for neutral systems (the default; fit(..., method="calibration-free")).  The response is
the exact BERW function itself: no background, no calibration, no calibration error.  Charged systems have only the
calibration-based method."""
import os
import warnings

import numpy as np
import pytest

import tcf_berw as tb
from tcf_berw.extract import resolve_method
from tcf_berw.core.Constants import hbarc
from conftest import DATA

M_R = 4.758193725444


def test_method_resolution():
    n, c = tb.System(L=0, M_R=M_R), tb.System(L=0, M_R=M_R, Z1Z2=8.0)
    free, based = "calibration-free", "calibration-based"
    assert resolve_method(n) == free and resolve_method(n, free) == free and resolve_method(n, based) == based
    assert resolve_method(c) == based and resolve_method(c, based) == based
    assert resolve_method(c, cal=tb.SeparableCalibration()) == based          # charged: calibration inputs as before
    assert resolve_method(n, based, cal=tb.SeparableCalibration(), cal_levels_min=5, floor=1e-11) == based
    with pytest.raises(ValueError, match="neutral system"):
        resolve_method(c, free)
    for kw in (dict(cal=tb.SeparableCalibration()), dict(cal_levels_min=5), dict(floor=1e-11)):
        with pytest.raises(ValueError, match="method='calibration-based'"):
            resolve_method(n, **kw)                                           # neutral default: no silent switch
        with pytest.raises(ValueError, match="method='calibration-based'"):
            resolve_method(n, free, **kw)
    for bad in ("auto", "berw", "calibration", "exact"):
        with pytest.raises(ValueError, match="method must be"):
            resolve_method(n, bad)


def test_neutral_default_is_informational():
    """An expected choice of method should not trigger a warning."""
    s = tb.System(L=1, M_R=M_R)
    lv = tb.read_levels(os.path.join(DATA, "levels", "ws_Z0_L1.csv"))
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        p = tb.prepare(lv, s)
    assert not any("calibration-free" in str(w.message) for w in W)
    assert p.hyper["method"] == "calibration-free"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = tb.prepare(lv, s, method="calibration-free")
    assert not any("method='calibration-based'" in a for a in q.hyper["alerts"])
    assert np.array_equal(p.R, q.R) and np.array_equal(p.E, q.E)


def test_berw_quick_fit_and_problem():
    s = tb.System(L=1, M_R=M_R)
    lv = tb.read_levels(os.path.join(DATA, "levels", "ws_Z0_L1.csv"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = tb.prepare(lv, s)
        r = tb.fit(lv, s, order="auto", advice=False)
    assert p.hyper["method"] == "calibration-free" and p.calibration is None and p.G.shape[1] == 0 and r.calibration is None
    K = tb.solvers.free_K(tb.solvers.WoodsSaxon(), s, r.probes_MeV)
    assert np.all(np.abs(r.K_probe / K - 1) < 1e-7)


def test_berw_uses_the_bound_state():
    """Woods-Saxon s wave: a bound state near -13.4 MeV at hbar omega = 1 MeV.  No calibration coverage is needed, so
    the calibration-free method uses it (the calibration-based one with the default repulsive calibration drops it); the
    expansion interval then starts at the bound level."""
    s = tb.System(L=0, M_R=M_R)
    lv = tb.solvers.level_table(tb.solvers.WoodsSaxon(), s, [1.0, 1.5, 2.0, 3.0])
    E = np.asarray(lv["E_MeV"], float)
    assert E.min() < 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = tb.prepare(lv, s)
    assert p.hyper["method"] == "calibration-free" and abs(p.E.min() * hbarc - E.min()) < 1e-9
    assert p.hyper["t_range"][0] < 0 and not any("bound-state levels" in a for a in p.hyper["alerts"])
