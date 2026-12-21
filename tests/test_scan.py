"""The truncation scan: the same prepared problem on another truncation, and the full scan on a small paper system."""
import os
import numpy as np
import pytest

import tcf_berw as tb
from tcf_berw import extract as X
from conftest import DATA

M_R = 4.758193725444


def _cal(L, Z, s):
    d = np.load(os.path.join(DATA, "calibration", f"L{L}_Z{Z}_R1.0.npz"))
    return tb.calibrate(s, np.unique(d["omega"]), tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"])),
                        data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"]), cal_min_levels="L+3")


def test_with_truncation_rebuilds_only_the_design():
    s = tb.System(L=2, M_R=M_R); lv = tb.read_levels(os.path.join(DATA, "levels", "ws_Z0_L2.csv"))
    p = X.prepare(lv, s, calibration=_cal(2, 0, s), method="calibration-based")
    q = X.with_truncation(p, (20, 7))
    assert q.F.shape == (len(p.R), 21 * 8) and q.hyper["truncation"] == [20, 7] and p.hyper["truncation"] == [15, 6]
    assert q.R is p.R and q.G is p.G and np.array_equal(q.F[:, :16], p.F[:, :16])      # b = 0, a <= 15 columns agree
    r = X.with_truncation(q, (15, 6)); assert np.array_equal(r.F, p.F) and r.terms == p.terms
    with pytest.raises(ValueError):
        tb.truncation_scan(lv, s, [(15, 6)])


@pytest.mark.slow
def test_truncation_scan_small_system():
    s = tb.System(L=4, M_R=M_R, Z1Z2=4.0); lv = tb.read_levels(os.path.join(DATA, "levels", "pb_Z4_L4.csv"))
    sc = tb.truncation_scan(lv, s, [(15, 6), (25, 9)], n_jobs=5, calibration=_cal(4, 4, s), method="calibration-based")
    assert len(sc.results) == 2 and sc.K.shape == sc.band.shape == (2, len(sc.E_MeV)) and sc.max_shift[0] == 0.0
    assert sc.converged == (sc.max_shift[1] <= 1.0) and len(sc.table()) == 2 and "reference" in sc.report()
