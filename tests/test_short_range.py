"""Finite-range calibration in higher partial waves and near unresolved poles."""
import numpy as np
import pytest

import tcf_berw as tb
from tcf_berw import calibration as cal
from tcf_berw.core.separable_green import levels
from tcf_berw.core.Constants import hbarc as HB

M = 4.758193725444


def neutral_poles(L):
    return (2 * np.arange(12) + L + 1.5) / HB


@pytest.mark.parametrize("L", [3, 4])
def test_unresolved_root_is_not_silently_lost(L):
    with pytest.raises(ArithmeticError, match="background pole"):
        levels(M, L, 0., 1/HB, .025, 1., neutral_poles(L), 10/HB)


def test_shifted_poles_cannot_be_taken_for_eigenvalues():
    # A shifted bracketing endpoint crosses the first root, so its
    # characteristic sign disagrees with rank-one interlacing.
    poles = neutral_poles(2)
    poles[0] += .01/HB
    with pytest.raises(ArithmeticError, match="background pole"):
        levels(M, 2, 0., 1/HB, .3, 1., poles, 8/HB)


def test_small_range_d_wave_and_last_partial_interval():
    s = tb.System(2, M, E_cap_MeV=6)
    data = tb.calibration_levels(s, tb.SeparableCalibration(.3), [1/HB])
    mesh = tb.solvers.trapped_levels(tb.solvers.Separable(R=.3, lam=1.), s, 1.)
    assert len(data.E) == len(mesh) == 2
    np.testing.assert_allclose(data.E * HB, mesh, rtol=1e-10)
    assert np.isfinite(data.U_corr).all()


def test_pole_warning_and_failure_depend_on_gap():
    s = tb.System(4, M)
    w = 1/HB
    pole = neutral_poles(4)[0]
    for radius in (.3, .5):
        c = tb.SeparableCalibration(radius)
        with pytest.warns(tb.TCFBERWWarning, match="pole separation"):
            cal._check_gaps(s, c, w, np.array([pole*(1+1e-8)]))
        with pytest.raises(ArithmeticError, match="Unresolved"):
            cal._check_gaps(s, c, w, np.array([pole]))


def test_short_range_match_covers_each_lowest_level():
    s = tb.System(2, M)
    lv = dict(E_MeV=np.array([2.8, 5.6]), omega_MeV=np.array([1., 2.]))
    c = tb.match_calibration(lv, s, R=.3, verbose=False)
    assert c.lam < 0
    for w, e in zip(lv["omega_MeV"], lv["E_MeV"]):
        low = cal._lowest_cal_level(s, c.R, c.lam, w/HB)*HB
        assert -s.E_cap_MeV <= low <= e


def test_cache_distinguishes_finely_tuned_strengths():
    s = tb.System(1, M)
    a = tb.SeparableCalibration(.025, -2.25)
    b = tb.SeparableCalibration(.025, np.nextafter(a.lam, 0.))
    assert cal._cal_path(s, a, .01) != cal._cal_path(s, b, .01)


def test_roundoff_probe_checks_cached_guard(monkeypatch, tmp_path):
    monkeypatch.setenv("TCF_BERW_POLE_CACHE", str(tmp_path))
    s = tb.System(2, M, E_cap_MeV=3.)
    c = tb.SeparableCalibration(.3)
    w = 1/HB
    ev = np.array([neutral_poles(2)[0] + 1.e-5/HB])
    u0 = cal.U0(s, ev, w)
    cal.save_npz(cal._cal_path(s, c, w), E=ev, U0=u0, K_exact=u0+1.e-6)
    with pytest.warns(tb.TCFBERWWarning, match="sensitive to roundoff"):
        tb.calibration_levels(s, c, [w])


@pytest.mark.parametrize("radius,expected", [(.3, "green"), (.5, "mesh"), (1., "mesh")])
def test_solver_selection_and_cache(radius, expected):
    s = tb.System(2, M)
    c = tb.SeparableCalibration(radius)
    assert c.solver == "auto" and c.resolved_solver == expected
    paths = {}
    for solver in ("mesh", "green"):
        explicit = tb.SeparableCalibration(radius, solver=solver)
        assert explicit.resolved_solver == solver
        paths[solver] = cal._cal_path(s, explicit, 1/HB)
    assert paths["mesh"] != paths["green"]
    assert cal._cal_path(s, c, 1/HB) == paths[expected]
    with pytest.raises(ValueError, match="solver"):
        tb.SeparableCalibration(radius, solver="other")


def test_solver_override_at_fixed_range():
    s = tb.System(2, M, E_cap_MeV=7)
    w = 1/HB
    mesh = tb.calibration_levels(s, tb.SeparableCalibration(.5, solver="mesh"), [w])
    green = tb.calibration_levels(s, tb.SeparableCalibration(.5, solver="green"), [w])
    common = mesh.E[mesh.E < 1.1*s.E_cap_MeV/HB]
    assert len(common) == len(green.E) == 3
    np.testing.assert_allclose(green.E, common, rtol=1e-10)


@pytest.mark.parametrize("radius,solver", [(.3, "mesh"), (.5, "green")])
def test_matching_preserves_explicit_solver(radius, solver):
    s = tb.System(0, M)
    lv = dict(E_MeV=[1.], omega_MeV=[1.])
    c = tb.match_calibration(lv, s, R=radius, solver=solver, verbose=False)
    assert c.solver == solver and c.lam < 0
    assert cal._lowest_cal_level(s, c.R, c.lam, 1/HB, solver=c.solver)*HB <= 1.


def test_cli_forwards_calibration_solver(monkeypatch, tmp_path):
    from tcf_berw.cli import main
    path = tmp_path / "levels.csv"
    tb.write_levels(path, dict(E_MeV=[1.], omega_MeV=[1.]))
    args = ["fit", str(path), "--mass", "938.92", "--L", "0", "--method",
            "calibration-based", "--Rcal", "0.5", "--cal-solver", "green"]
    with pytest.raises(SystemExit) as err:
        main(args + ["--cal-solver", "other"])
    assert err.value.code == 2

    class Checked(Exception):
        pass

    def check_fit(*args, cal, **kwargs):
        assert cal.R == .5 and cal.solver == "green"
        raise Checked

    monkeypatch.setattr(tb, "fit", check_fit)
    for extra in ([], ["--match-cal"]):
        with pytest.raises(Checked):
            main(args + extra + ["--out", str(tmp_path / "fit")])
