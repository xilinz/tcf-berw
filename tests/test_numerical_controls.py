"""Calibration choices, matched pole sensitivity and reference convergence."""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

import tcf_berw as tb
from tcf_berw import calibration, pole_check
from tcf_berw.core.Constants import hbarc as HB
from tcf_berw.core.nonlocal_potential import panel_gauss

S = tb.System.from_mass(0, 938.92)


def test_manual_final_degree(monkeypatch):
    # The synthetic calibration below uses a zero background.
    monkeypatch.setattr("tcf_berw.calibration.U0", lambda system, e, omega: np.zeros_like(e))
    E = np.arange(2., 45., 5.) / HB
    w = np.full_like(E, .01)
    data = tb.CalibrationData(E, w, np.zeros_like(E), 1. + E**3)
    fit = tb.calibrate(S, [.01], data=data, cal_degree=3)
    assert fit.fits.degree_used == {.01: 3}
    assert not fit.fits.cv_scores[.01]
    np.testing.assert_allclose(fit.U_cal(E, w), data.K_exact, atol=1e-14)
    for invalid in (len(E) - 1, -1, True, 1.5):
        with pytest.raises(ValueError, match="cal_degree"):
            tb.calibrate(S, [.01], data=data, cal_degree=invalid)


def test_coincident_frequencies(monkeypatch, tmp_path):
    monkeypatch.setattr(calibration, "_levels_one", lambda *a: (np.array([.1]), np.array([0.]), np.array([1.]), None))
    monkeypatch.setenv("TCF_BERW_POLE_CACHE", str(tmp_path))
    d = tb.calibration_levels(S, tb.SeparableCalibration(), [.01, .01, .01 + 1e-17])
    assert len(d.E) == 1


def test_matched_pole_projection_and_coverage(monkeypatch):
    bg = SimpleNamespace(E_n_list=np.arange(1., 9.), residue_list=np.ones(8))
    monkeypatch.setattr(pole_check, "background", lambda *args: bg)
    s = dataclasses.replace(S, Z1Z2=1, pole_count=8, shoot_max_MeV=150.)
    x = np.array([.1, .4, .7, 1.])
    c = SimpleNamespace(slices=SimpleNamespace(sl={.01: (x, None)}),
                        fits=SimpleNamespace(degree_used={.01: 1}))
    def run(y):
        return pole_check.screen(s, c, np.array([y]), np.array([.01]), np.zeros((1, 0)), np.ones(1))
    check, msgs = run(.5)
    tail = lambda z: sum((z/e)**2/(e-z) for e in [7., 8.])
    expected = abs(tail(.5) - np.polyval(np.polyfit(x, tail(x), 1), .5))
    assert check["max_shift_over_sd"] == pytest.approx(expected)
    assert any("shooting" in m for m in msgs)
    assert run(6.5)[0]["skipped_MeV"]


def test_panel_remainder():
    r, w = panel_gauss(1.13, .5, 12)
    assert w @ r == pytest.approx(1.13**2 / 2)


def test_adaptive_references():
    inter = tb.solvers.WoodsSaxon()
    ref, info = tb.solvers.free_K(inter, S, [10.], tol=1e-9, return_info=True)
    assert info["radius_change"] < 1e-9
    np.testing.assert_allclose(ref, tb.solvers.free_K(inter, S, [10.]), rtol=1e-9)
    with pytest.raises(ArithmeticError, match="max_nodes"):
        tb.solvers.free_K(tb.solvers.PereyBuck(), S, [10.], tol=1e-9, max_nodes=12)


@pytest.mark.slow
@pytest.mark.parametrize("inter", [tb.solvers.PereyBuck(R=6., a=1.), tb.solvers.PereyBuck(beta=.2)])
def test_adaptive_nonlocal(inter):
    value, info = tb.solvers.free_K(inter, S, [10.], tol=1e-9, return_info=True)
    assert np.all(np.isfinite(value))
    assert max(info["radius_change"], info["panel_change"]) <= 1e-9
    assert info["radius_fm"] > 20. and info["panel_fm"] <= .5


def test_nondefault_pole_count_requires_matching_background():
    s = dataclasses.replace(S, pole_count=301)
    e = np.array([.015, .031, .05, .071])
    w = np.full_like(e, .02)
    u = calibration.U0(S, e, .02)
    d = tb.CalibrationData(e, w, u, np.zeros_like(e))
    with pytest.raises(ValueError, match="Supplied U0"):
        tb.calibrate(s, [.02], data=d)
    d.U0 = calibration.U0(s, e, .02)
    tb.calibrate(s, [.02], data=d)


def test_long_local_tail():
    inter = tb.solvers.Local(lambda r: -np.exp(-r / 3.0))
    k, info = tb.solvers.free_K(inter, S, [1.], tol=1e-8, return_info=True)
    assert info["radius_fm"] > 80 and np.all(np.isfinite(k))
    with pytest.raises(ArithmeticError, match="matching radius"):
        tb.solvers.free_K(inter, S, [1.], tol=1e-8, max_steps=1)


@pytest.mark.slow
def test_charged_cancellation():
    # Independent 32-digit calculation with unscaled Coulomb functions.
    s = tb.System(4, 4.758193725444, 4)
    result, info = calibration.free_K_separable(
        s, tb.SeparableCalibration(), .44181695602857035, return_diagnostics=True)
    assert result[0] == pytest.approx(-.3546715526148543, abs=1e-11, rel=0)
    assert info[0]["radial_change"] <= 1e-11 and info[0]["mesh_change"] <= 1e-11


def test_cache_preserves_frequency_after_merging():
    cal = tb.SeparableCalibration()
    w = .01
    assert calibration._cal_path(S, cal, w) != calibration._cal_path(S, cal, np.nextafter(w, 1.))


@pytest.mark.parametrize("potential", [tb.solvers.WoodsSaxon(), tb.solvers.Gaussian()])
def test_finite_charge_s_wave_start_radius(potential):
    from tcf_berw.solvers.free import _local_K

    system = tb.System(0, 4.758193725444, 8)
    for energy in (1., 10., 20.):
        args = (potential, system.M_R, 0, system.alpha_c, energy / HB)
        reference = _local_K(*args, r0=1e-7)
        assert _local_K(*args) == pytest.approx(reference, rel=5e-13, abs=1e-15)


@pytest.mark.parametrize("option", ["cal_min_levels", "cal_levels_min"])
def test_inconsistent_prepared_calibration(option):
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "data"
    system = tb.System(3, 4.758193725444)
    data = tb.CalibrationData.load(root / "calibration/L3_Z0_R1.0.npz")
    cal = tb.calibrate(system, np.unique(data.omega), data=data)
    levels = tb.read_levels(root / "levels/ws_Z0_L3.csv")
    with pytest.raises(ValueError, match=option + " conflicts"):
        tb.prepare(levels, system, calibration=cal, method="calibration-based", **{option: 1})


def test_calibration_warnings_identify_caller():
    import warnings
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "data"
    system = tb.System(3, 4.758193725444)
    data = tb.CalibrationData.load(root / "calibration/L3_Z0_R1.0.npz")
    cal = tb.calibrate(system, np.unique(data.omega), data=data, cal_min_levels="L+3")
    levels = tb.read_levels(root / "levels/ws_Z0_L3.csv")
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", tb.TCFBERWWarning)
        tb.prepare(levels, system, calibration=cal, method="calibration-based")
    messages = [w for w in recorded if issubclass(w.category, tb.TCFBERWWarning)]
    assert messages and all(Path(w.filename).resolve() == Path(__file__).resolve() for w in messages)
