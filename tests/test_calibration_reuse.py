"""Persisted calibration data must use the same interaction and background on reuse."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import tcf_berw as tb
from tcf_berw.background import U0
from tcf_berw.core import neutral_precision
from tcf_berw.core.Constants import hbarc as HB


S = tb.System(0, 4.758193725444)
W = 1 / HB


@pytest.mark.parametrize("digits", [None, 50])
def test_saved_calibration_settings(tmp_path, monkeypatch, digits):
    monkeypatch.setenv("TCF_BERW_POLE_CACHE", str(tmp_path))
    system = replace(S, pole_count=301)
    cal = tb.SeparableCalibration(.5, lam=.8, precision=digits)
    table = tb.calibration_levels(system, cal, [W])
    path = tmp_path / "saved.npz"
    table.save(path)
    saved = tb.CalibrationData.load(path)
    assert (saved.system, saved.interaction) == (system, cal)
    monkeypatch.setattr(neutral_precision, "refine", lambda *a: pytest.fail("unexpected root search"))
    for other in [tb.SeparableCalibration(), replace(cal, lam=1.)]:
        with pytest.raises(ValueError, match="interaction"):
            tb.calibrate(system, [W], other, data=saved)
    for field, value in dict(pole_count=151, shoot_max_MeV=200., L=1, M_R=4.).items():
        with pytest.raises(ValueError, match=field):
            tb.calibrate(replace(system, **{field: value}), [W], data=saved)
    fit = tb.calibrate(system, [W], data=saved)
    assert fit.cal == cal
    np.testing.assert_array_equal(fit.data.U_corr, table.U_corr)
    fit.data.save(path)
    assert tb.CalibrationData.load(path).system == system
    if digits:
        with pytest.raises(ValueError, match="Regenerate"):
            tb.calibrate(system, [W], cal, data=replace(saved, system=None))
        with pytest.raises(ValueError, match="refined correction"):
            tb.calibrate(system, [W], cal, data=replace(saved, U0=saved.U0 + .1))


@pytest.mark.parametrize("n,m", [(151, 301), (301, 151)])
def test_older_arrays_check_both_directions(tmp_path, n, m):
    path = tmp_path / "old.npz"
    e = np.array([2., 5., 8., 10.]) / HB
    source = replace(S, pole_count=n)
    np.savez(path, E=e, omega=np.full_like(e, W), U0=U0(source, e, W), K_exact=e**2)
    data = tb.CalibrationData.load(path)
    tb.calibrate(source, [W], data=data)
    with pytest.raises(ValueError, match="Supplied U0"):
        tb.calibrate(replace(S, pole_count=m), [W], data=data)


@pytest.mark.parametrize("option", ["cal_levels_min", "cal_min_levels"])
@pytest.mark.parametrize("value", [True, 2.5, "L+1", 0, -1])
def test_invalid_counts(option, value):
    with pytest.raises(ValueError, match=option):
        tb.calibrate(S, [W], **{option: value})


def test_extended_amplitude_limit(monkeypatch):
    from tcf_berw.protocol import calerr

    root = Path(__file__).resolve().parents[1] / "data"
    data = tb.CalibrationData.load(root / "calibration/L0_Z0_R1.0.npz")
    cal = tb.calibrate(S, np.unique(data.omega), data=data, cal_levels_min=3)
    levels = tb.read_levels(root / "levels/ws_Z0_L0.csv")
    with pytest.warns(tb.TCFBERWWarning, match="upper kappa grid limit"):
        p = tb.prepare(levels, S, calibration=cal, method="calibration-based")
    assert any("upper kappa grid limit" in a for a in p.hyper["alerts"])
    assert p.hyper["kappa_ext"] == 10
    floor, _ = calerr.precision_floor(cal.slices)
    wide = calerr.cross_omega_fit_groups(cal.slices, floor, kaps=np.geomspace(.1, 1e6, 281))
    assert not wide[1]["at_kappa_limit"] and wide[1]["kappa_ML"] > 10


def test_saved_background_rounding_tolerance():
    e = np.array([2., 5., 8., 10.]) / HB
    u = U0(S, e, W)
    data = tb.CalibrationData(e, np.full_like(e, W), u * (1 + 5e-12), e**2)
    result = tb.calibrate(S, [W], data=data)
    np.testing.assert_array_equal(result.data.U0, data.U0)
    with pytest.raises(ValueError, match="Supplied U0"):
        tb.calibrate(S, [W], data=replace(data, U0=u * (1 + 2e-11)))


@pytest.mark.filterwarnings("ignore::tcf_berw.alerts.TCFBERWWarning")
def test_sensitivity_alerts_survive_cache_and_table_reuse(tmp_path, monkeypatch):
    monkeypatch.setenv("TCF_BERW_POLE_CACHE", str(tmp_path))
    s = replace(S, L=3)
    cal = tb.SeparableCalibration(R=.5)
    w = np.arange(1., 2.1, .25) / HB
    table = tb.calibration_levels(s, cal, w)
    assert any("pole separation" in a for a in table.alerts)
    assert any("sensitive to roundoff" in a for a in table.alerts)
    assert tb.calibration_levels(s, cal, w).alerts == table.alerts
    path = tmp_path / "short_range.npz"
    table.save(path)
    saved = tb.CalibrationData.load(path)
    assert saved.alerts == table.alerts
    prepared = tb.calibrate(s, w, data=saved)
    levels = dict(omega_MeV=table.omega * HB, E_MeV=table.E * HB)
    result = tb.fit(levels, s, calibration=prepared, method="calibration-based", order=4)
    for message in table.alerts:
        assert result.hyper["alerts"].count(message) == 1
