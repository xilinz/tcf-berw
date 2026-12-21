"""Finite-range neutral calibration and persistence of the pre-rounded difference."""
import mpmath as mp
import numpy as np
import pytest

import tcf_berw as tb
from tcf_berw.calibration import HB, _cal_path
from tcf_berw.background import U0
from tcf_berw.core.neutral_precision import refine


def test_neutral_refinement(tmp_path, monkeypatch):
    monkeypatch.setenv("TCF_BERW_POLE_CACHE", str(tmp_path))
    s = tb.System(3, 4.758193725444)
    w = 1.0000000020270923 / HB
    old = mp.mp.dps
    coarse = tb.SeparableCalibration(.5)
    fine = tb.SeparableCalibration(.5, precision=50)
    assert _cal_path(s, coarse, w) != _cal_path(s, fine, w)
    with pytest.warns(tb.TCFBERWWarning, match="pole separation"):
        a = tb.calibration_levels(s, fine, [w])
    # Reference correction checked at 70 decimal digits.
    assert a.U_corr[0] == pytest.approx(-0.06116649410029609, rel=2e-14, abs=0)
    assert a.U_corr[0] != a.K_exact[0] - a.U0[0]
    with pytest.warns(tb.TCFBERWWarning, match="pole separation"):
        cached = tb.calibration_levels(s, fine, [w])
    np.testing.assert_array_equal(a.U_corr, cached.U_corr)
    path = tmp_path / "data.npz"
    a.save(path)
    saved = tb.CalibrationData.load(path)
    prepared = tb.calibrate(s, [w], fine, data=saved)
    assert prepared.data.precision == 50
    np.testing.assert_array_equal(prepared.data.U_corr, a.U_corr)
    assert mp.mp.dps == old


def test_neutral_refinement_matches_mesh_and_changes_pole_sum():
    s = tb.System(0, 4.758193725444)
    w = 2 / HB
    cal = tb.SeparableCalibration(1., lam=0.7, precision=40)
    seeds = tb.calibration_levels(s, tb.SeparableCalibration(1., lam=0.7), [w])
    e, u, k, corr = refine(s, cal, w, seeds.E[:4])
    np.testing.assert_allclose(e, seeds.E[:4], rtol=1e-10)
    np.testing.assert_allclose(k, seeds.K_exact[:4], rtol=1e-10)
    # Compare the pole sums at the same energy. A mesh energy shift changes U0.
    np.testing.assert_allclose(u, U0(s, e, w), rtol=1e-12)
    longer = tb.System(0, s.M_R, pole_count=301)
    assert np.any(refine(longer, cal, w, e)[3] != corr)


def test_precision_restrictions():
    for value in (0, 29, 50.1, True):
        with pytest.raises(ValueError, match="precision"):
            tb.SeparableCalibration(precision=value)
    with pytest.raises(ValueError, match="neutral"):
        tb.calibration_levels(tb.System(0, 4.75, Z1Z2=8), tb.SeparableCalibration(precision=50), [.01])
