"""Paper cases reproduced end to end: a charged nonlocal case and a high partial wave.

Each fit must reproduce the stored paper result (reproduce_paper/results/calibration_based/*_summary.json, to a fraction of its band; see _check)
and agree with the exact K.  The charged
case runs with an empty write cache, so it also checks that the shipped pole sets (tcf_berw/data/poles) cover it: no pole set
is computed.  A few minutes each with 5 processes."""
import json
import os

import numpy as np
import pytest

import tcf_berw as tb
import tcf_berw.background as B
from tcf_berw.core.Constants import hbarc
from conftest import DATA

M_R = 4.758193725444                       # reduced mass mu c^2 = 938.92 MeV, in fm^-1
RESULTS = os.path.join(os.path.dirname(DATA), "reproduce_paper", "results", "calibration_based")


def _reproduce(pot, Z, L):
    system = tb.System(L=L, M_R=M_R, Z1Z2=float(Z))
    d = np.load(os.path.join(DATA, "calibration", f"L{L}_Z{Z}_R1.0.npz"))
    calib = tb.calibrate(system, np.unique(d["omega"]), tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"])),
                         data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"]), cal_min_levels="L+3")
    levels = tb.read_levels(os.path.join(DATA, "levels", f"{pot}_Z{Z}_L{L}.csv"))
    return system, levels, tb.fit(levels, system, calibration=calib, method="calibration-based", n_jobs=5)


def _stored(name):
    p = os.path.join(RESULTS, f"{name}_summary.json")
    if not os.path.exists(p):
        pytest.skip(f"{p} not available")
    return json.load(open(p))


def _check(res, ref, K_exact, max_rel_err):
    """The stored results were computed with Python 3.13, numpy 2.4 (OpenBLAS); there the fit reproduces K to 1e-12.
    Another numerical stack changes the last digits of the linear algebra, which can change discrete choices of the fit
    (the grid point chosen by the cross-validation, in a replicate or in the full fit).  So the test asks for the same J,
    K within the stored band (the result changes by less than its own uncertainty) and the band within a factor 1.5;
    the accuracy itself is checked against the exact K."""
    assert res.J == ref["J"]
    K_ref, band_ref = np.asarray(ref["K"]), np.asarray(ref["band"])
    assert np.all(np.abs(res.K_probe - K_ref) <= band_ref), (res.K_probe, K_ref, band_ref)
    assert np.all((res.band_probe > band_ref / 1.5) & (res.band_probe < 1.5 * band_ref)), (res.band_probe, band_ref)
    b = res.benchmark(K_exact)
    assert np.all(b["rel_err"] < max_rel_err) and np.all(b["err_over_band"] < 3)


@pytest.mark.slow
def test_pb_charged_L1_from_shipped_poles(tmp_path, monkeypatch):
    monkeypatch.setenv("TCF_BERW_POLE_CACHE", str(tmp_path))      # empty write cache
    B._MEM.clear()
    system = tb.System(L=1, M_R=M_R, Z1Z2=8.0)
    levels = tb.read_levels(os.path.join(DATA, "levels", "pb_Z8_L1.csv"))
    om = np.unique(np.asarray(levels["omega_MeV"], float)) / hbarc
    assert all(B.is_cached(system, float(w)) for w in om), "tcf_berw/data/poles does not cover pb_Z8_L1"
    system, levels, res = _reproduce("pb", 8, 1)
    assert not [f for f in os.listdir(tmp_path) if f.startswith("poles_")], "a pole set was computed"
    _check(res, _stored("pb_Z8_L1"), tb.solvers.free_K(tb.solvers.PereyBuck(), system, res.probes_MeV), 1e-8)


@pytest.mark.slow
def test_ws_neutral_L4():
    system, levels, res = _reproduce("ws", 0, 4)
    _check(res, _stored("ws_Z0_L4"), tb.solvers.free_K(tb.solvers.WoodsSaxon(), system, res.probes_MeV), 1e-6)
