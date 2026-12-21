"""The whole procedure on an exported case (Woods-Saxon, neutral, L = 2): ~2 min with 5 processes."""
import json, os
import numpy as np
import pytest

import tcf_berw as tb
from conftest import DATA

M_R = 4.758193725444


@pytest.mark.slow
def test_ws_neutral_L2(tmp_path):
    s = tb.System(L=2, M_R=M_R)
    d = np.load(os.path.join(DATA, "calibration", "L2_Z0_R1.0.npz"))
    calib = tb.calibrate(s, np.unique(d["omega"]), data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"]), cal_min_levels="L+3")
    res = tb.fit(tb.read_levels(os.path.join(DATA, "levels", "ws_Z0_L2.csv")), s, calibration=calib, method="calibration-based", n_jobs=5)
    Kt = tb.solvers.free_K(tb.solvers.WoodsSaxon(), s, res.probes_MeV)
    b = res.benchmark(Kt)
    assert np.all(b["rel_err"] < 1e-8) and np.all(b["err_over_band"] < 3) and np.all(b["phase_err_deg"] < 1e-6)
    summary = tb.save_result(res, str(tmp_path / "ws"))
    assert summary["J"] == res.J and len(json.load(open(tmp_path / "ws_summary.json"))["K"]) == 3
    # the extracted K(E) as an exact function: agrees with the probe values, survives save/load, is accurate between
    # levels, and extrapolates outside the fitted window with a warning
    k = tb.load_K(str(tmp_path / "ws"))
    assert np.allclose(k(res.probes_MeV), res.K_probe, rtol=1e-14, atol=0)
    assert np.allclose(k.band(res.probes_MeV), res.band_probe, rtol=1e-5, atol=0)
    E = np.linspace(k.E_range_MeV[0] + 1.0, k.E_range_MeV[1] - 1.0, 9)
    assert np.all(np.abs(k(E) / tb.solvers.free_K(tb.solvers.WoodsSaxon(), s, E) - 1) < 1e-7)
    with pytest.warns(tb.ExtrapolationWarning, match="above the end of the expansion interval"):
        assert np.isfinite(k(s.E_cap_MeV + 1.0)).all()
    with pytest.warns(tb.ExtrapolationWarning, match="between the highest level used"):
        k(0.5 * (k.E_range_MeV[1] + s.E_cap_MeV))
    with pytest.warns(tb.TCFBERWWarning, match="E <= 0"):
        assert np.isnan(k.phase_deg(np.array([-1.0])))[0]
    # the level-by-level comparison: raw K at every level used, and the trap contamination the fit removed
    lb = res.level_by_level()
    assert len(lb["E_MeV"]) == len(res.levels["E_MeV"]) and np.all(np.isfinite(lb["phase_raw_deg"]))
    assert np.max(np.abs(lb["phase_raw_deg"] - lb["phase_free_deg"])) > 1e-3
