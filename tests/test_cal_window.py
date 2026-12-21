"""cal_levels_min: trap frequencies short of L + 3 calibration levels below E_cap are kept by extending their
calibration window; the slices that already had enough levels are unchanged (bit-identical)."""
import os
import numpy as np
import pytest

import tcf_berw as tb
from tcf_berw.core.Constants import hbarc as HB

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "calibration", "L2_Z8_R1.0.npz")


def _cal(n_min):
    d = np.load(DATA); s = tb.System(L=2, M_R=4.758193725444, Z1Z2=8.0)
    data = tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"])
    return tb.calibrate(s, np.unique(d["omega"]), tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"])),
                        data=data, cal_levels_min=n_min, cal_min_levels="L+3")


@pytest.mark.skipif(not os.path.exists(DATA), reason="exported calibration data not present")
def test_extension_keeps_high_omega_and_leaves_the_rest_unchanged():
    base, ext = _cal(None), _cal(5)
    kb, ke = set(base.fits.fits), set(ext.fits.fits)
    assert kb < ke and max(ke) * HB > 2 * max(kb) * HB                 # 3.25 MeV -> beyond 6.5 MeV
    assert base.extended_MeV == () and min(ext.extended_MeV) > max(kb) * HB
    for w in kb:                                                        # untouched slices: identical fits
        assert np.array_equal(base.fits.fits[w][4], ext.fits.fits[w][4])
        assert np.array_equal(base.slices.coef[w], ext.slices.coef[w]) if w in base.slices.coef else True
    E = np.array([20.0, 30.0]) / HB; w = min(ext.extended_MeV) / HB
    assert np.all(np.isfinite(ext.U_cal(E, np.full(2, w))))


@pytest.mark.skipif(not os.path.exists(DATA), reason="exported calibration data not present")
def test_cal_levels_min_below_L_plus_3_rejected():
    with pytest.raises(ValueError):
        _cal(4)


@pytest.mark.slow
@pytest.mark.skipif(not os.path.exists(DATA), reason="exported calibration data not present")
def test_extended_slices_form_their_own_error_group():
    """Extended slices have their own energy interval: their calibration errors are not correlated with the
    common-window slices and get their own (ell, kappa); without extension there is a single group."""
    from tcf_berw.protocol import calerr as CE
    base, ext = _cal(None), _cal(5)
    assert base.slices.groups == [0] and ext.slices.groups == [0, 1]
    cs = ext.slices; ws = sorted(cs.sl)
    assert all(cs.group(w) == (w * HB > max(base.fits.fits) * HB * (1 + 1e-9)) for w in ws)
    f, _ = CE.precision_floor(cs)
    hg = CE.cross_omega_fit_groups(cs, f)
    h0 = CE.cross_omega_fit(base.slices, CE.precision_floor(base.slices)[0])
    assert set(hg) == {0, 1} and hg[0]["ell_MeV"] == h0["ell_MeV"] and hg[0]["kappa_ML"] == h0["kappa_ML"]
    E = np.concatenate([cs.sl[w][0][:2] for w in ws]); om = np.repeat(ws, 2)
    G, D = CE.nuisance(cs, E, om, {0: 3.0, 1: 3.0}, {0: 1.0, 1: 1.0}, f)
    C = G @ G.T; g = np.array([cs.group(w) for w in om])
    assert np.all(np.isfinite(C)) and np.max(np.abs(C[np.ix_(g == 0, g == 1)])) == 0.0
    G1, _ = CE.nuisance(cs, E, om, {0: 3.0, 1: 3.0}, {0: 1.0, 1: 2.0}, f)
    C1 = G1 @ G1.T
    assert np.allclose(C1[np.ix_(g == 0, g == 0)], C[np.ix_(g == 0, g == 0)], rtol=1e-10, atol=0)
    assert np.allclose(C1[np.ix_(g == 1, g == 1)], 4 * C[np.ix_(g == 1, g == 1)], rtol=1e-8, atol=1e-300)


@pytest.mark.skipif(not os.path.exists(DATA), reason="exported calibration data not present")
def test_default_and_one_level_option():
    """Lowering the minimum adds sparse frequencies without changing the shared fits."""
    d = np.load(DATA); s = tb.System(L=2, M_R=4.758193725444, Z1Z2=8.0)
    data = tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"])
    cal = tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"]))
    default = tb.calibrate(s, np.unique(d["omega"]), cal, data=data)
    sparse = tb.calibrate(s, np.unique(d["omega"]), cal, data=data, cal_min_levels=1)
    assert default.cal_min_levels == 5 and sparse.cal_min_levels == 1
    assert set(default.fits.fits) < set(sparse.fits.fits)
    assert min(sparse.fits.degree_used.values()) < s.mu
    assert not default.extended_MeV and not sparse.extended_MeV
    for w in default.fits.fits:
        np.testing.assert_array_equal(default.fits.fits[w][4], sparse.fits.fits[w][4])


def _irregular(counts, L=0, **options):
    """Counts exclude the two interpolation candidates above 40 MeV."""
    s = tb.System(L=L, M_R=4.758193725444)
    E = np.concatenate([np.r_[np.arange(n) * 5 + 2, 45, 52] for n in counts]) / HB
    w = np.repeat(np.arange(1, len(counts) + 1), np.array(counts) + 2) / HB
    data = tb.CalibrationData(E=E, omega=w, U0=np.zeros_like(E), K_exact=np.exp(E))
    # Synthetic response with a zero background, including on oscillator poles.
    from unittest.mock import patch
    with patch("tcf_berw.calibration.U0", lambda system, e, omega: np.zeros_like(e)):
        return tb.calibrate(s, np.unique(w), data=data, **options)


@pytest.mark.parametrize("L", range(5))
def test_default_counts_only_in_window_levels(L):
    counts = [L + 3, 1, L + 2, L + 3]
    default = _irregular(counts, L=L)
    assert default.cal_min_levels == L + 3
    np.testing.assert_allclose(default.dropped_MeV, [2, 3])
    assert not default.extended_MeV
    sparse = _irregular(counts, L=L, cal_min_levels=1)
    assert not sparse.dropped_MeV
    assert sparse.fits.degree_used[2 / HB] == 1


@pytest.mark.parametrize("minimum,n", [("L+3", 2), (4, 3), (2, 1)])
def test_interior_gap(minimum, n):
    cal = _irregular([6, n, 5], cal_min_levels=minimum)
    np.testing.assert_allclose(cal.dropped_MeV, [2])
    np.testing.assert_allclose(np.array(sorted(cal.slices.sl)) * HB, [1, 3])
    assert set(cal.fits.degree_used) == set(cal.slices.sl) == set(cal.data.omega)


def test_extend_before_enforcing_threshold():
    cal = _irregular([6, 2, 5], cal_min_levels="L+3", cal_levels_min=3)
    np.testing.assert_allclose(cal.extended_MeV, [2])
    assert not cal.dropped_MeV
    np.testing.assert_allclose(cal.slices.sl[2 / HB][0] * HB, [2, 7, 45, 52])


def test_incomplete_extension_retains_original_window_if_eligible():
    with pytest.warns(tb.TCFBERWWarning, match="5 levels.*2 MeV.*4 available"):
        cal = _irregular([6, 2, 1, 5], cal_min_levels=2, cal_levels_min=5)
    np.testing.assert_allclose(cal.dropped_MeV, [3])
    assert not cal.extended_MeV
    np.testing.assert_allclose(cal.slices.sl[2 / HB][0] * HB, [2, 7, 45])


def test_sparse_calibration_explains_why_floor_is_unavailable():
    cal = _irregular([3] * 6, cal_min_levels="L+3")
    levels = {"omega_MeV": np.arange(1., 7.), "E_MeV": np.full(6, 8.1)}
    with pytest.raises(ValueError, match="Insufficient calibration data.*noise floor"):
        tb.prepare(levels, cal.system, method="calibration-based", calibration=cal)
