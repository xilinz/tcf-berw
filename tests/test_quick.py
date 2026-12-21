"""Quick fit (fixed or automatic truncation), cost estimate, calibration cache."""
import os

import numpy as np
import pytest

import tcf_berw as tb

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def _shipped(L, Z):
    s = tb.System(L=L, M_R=4.758193725444, Z1Z2=Z)
    d = np.load(os.path.join(DATA, "calibration", f"L{L}_Z{Z}_R1.0.npz"))
    cal = tb.calibrate(s, np.unique(d["omega"]), data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"]), cal_min_levels="L+3")
    return s, cal


def test_quick_fit_auto_and_fixed():
    s, cal = _shipped(2, 0)
    lv = tb.read_levels(os.path.join(DATA, "levels", "ws_Z0_L2.csv"))
    r = tb.fit(lv, s, calibration=cal, method="calibration-based", order="auto")
    E = np.array([10.0, 20.0, 30.0]); Kt = tb.solvers.free_K(tb.solvers.WoodsSaxon(), s, E)
    q = r.hyper["quick"]
    assert r.free.quick and np.all(np.isnan(r.band(E)))
    assert np.max(np.abs(r.K_free(E) / Kt - 1)) < 6 * q["order_sensitivity"] + 1e-12
    assert np.max(np.abs(r.K_free(E) / Kt - 1)) < 1e-6
    r6 = tb.fit(lv, s, calibration=cal, method="calibration-based", order=6)
    assert r6.hyper["quick"]["order"] == 6
    with pytest.raises(ValueError, match="even N"):
        tb.fit(lv, s, calibration=cal, method="calibration-based", order=7)


def test_estimate_and_calibration_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TCF_BERW_POLE_CACHE", str(tmp_path))
    s = tb.System(L=0, M_R=4.758193725444, Z1Z2=0)
    lv = dict(omega_MeV=np.array([2.0, 2.0, 3.0]), E_MeV=np.array([5.0, 9.0, 7.0]))
    assert tb.estimate(lv, s)["uncached_calibration"] == []          # neutral default: closed form, no calibration
    e = tb.estimate(lv, s, n_jobs=5, method="calibration-based")
    assert e["n_omega"] == 2 and e["uncached_background"] == [] and len(e["uncached_calibration"]) == 2
    w = np.array([2.0]) / 197.3269804
    d1 = tb.calibration_levels(s, tb.SeparableCalibration(), w)
    assert len(tb.estimate(lv, s, method="calibration-based")["uncached_calibration"]) == 1
    d2 = tb.calibration_levels(s, tb.SeparableCalibration(), w)
    assert np.array_equal(d1.E, d2.E) and np.array_equal(d1.K_exact, d2.K_exact)


def test_truncation_option():
    s = tb.System(L=0, M_R=4.758193725444)
    lv = tb.read_levels(os.path.join(DATA, "levels", "gauss_Z0_L0.csv"))
    p = tb.extract.prepare(lv, s, method="calibration-free")
    assert p.hyper["truncation"] == [15, 6] and len(p.terms) == 16 * 7
    p = tb.extract.prepare(lv, s, method="calibration-free", truncation=(12, 4))
    assert p.hyper["truncation"] == [12, 4] and len(p.terms) == 13 * 5
    assert max(a for a, b in p.terms) == 12 and max(b for a, b in p.terms) == 4
    r = tb.extract.quick_solve(p, "auto")
    assert r.hyper["truncation"] == [12, 4]
    for bad in ((1, 4), (12, 0), (12.5, 4), (12,), "ab"):
        with pytest.raises(ValueError, match="truncation"):
            tb.extract.prepare(lv, s, method="calibration-free", truncation=bad)
