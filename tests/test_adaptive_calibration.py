"""Numerical checks of the calibration reference and independent degree selection."""
import math

import numpy as np
import pytest
from scipy.special import dawsn

import tcf_berw as tb
from tcf_berw import calibration as ca
from tcf_berw.core.Constants import hbarc as HB
from tcf_berw.protocol import calerr


def solver(L=0, Z=0, R=1.0):
    s = tb.System(L=L, M_R=4.758193725444, Z1Z2=Z)
    return ca.FreeSpaceSolver(ca.SeparableInteraction(s.M_R, s.alpha_c, 0., L, R))


@pytest.mark.parametrize("L,R,E,lam", [(0, 0.25, 1., -2.), (4, 1., 10., 1.), (6, 2., 20., 2.)])
def test_gaussian_principal_value(L, R, E, lam):
    f = solver(L, R=R)
    kR = R * np.sqrt(2 * f.inter.M_R * E / HB)
    b = np.sqrt(np.pi) * dawsn(kR) / kR
    for i in range(L + 1):
        b = kR**2 * b - 0.5 * math.gamma(i + 0.5)
    expected = -2 / np.pi * (1 / lam - b) * np.exp(kR**2) / R**(2 * L + 1)
    value, checks = f.converged_K(E / HB, lam)
    assert value == pytest.approx(expected, rel=1e-11, abs=1e-13)
    assert checks["mesh_change"] <= 1e-11 and checks["radial_change"] <= 1e-11
    assert checks["radius_factor"] > 8


def test_oscillatory_overlap_and_neutral_threshold():
    f = solver(1, R=4.)
    value = f.extract_effective_range_function(40 / HB, 1.)
    assert np.isfinite(value)
    assert value == pytest.approx(f._neutral_gaussian_K(40 / HB, 1., 50), rel=1e-10)
    assert f.extract_effective_range_function(0., 1.) == pytest.approx(
        -2 * (1 + math.gamma(1.5) / 2) / (np.pi * 4**3), rel=1e-14)


def test_charged_g_wave_tail():
    # Independent radial boundary matching with a 12 fm domain.
    s = tb.System(L=4, M_R=4.758193725444, Z1Z2=8.)
    v, info = ca.free_K_separable(s, tb.SeparableCalibration(), 10 / HB, return_diagnostics=True)
    assert v[0] == pytest.approx(-5.267914571798922, rel=2e-12)
    assert info[0]["method"] == "quadrature"
    assert tb.solvers.free_K(tb.solvers.Separable(), s, [10.])[0] == pytest.approx(v[0], rel=2e-14)


@pytest.mark.parametrize("source", ["mesh", "radius"])
def test_grid_failure_is_reported(monkeypatch, source):
    f = solver(2, Z=8)
    def unstable(grid, E, lam):
        return grid.r_max if source == "radius" else grid.N_GL
    monkeypatch.setattr(ca.FreeSpaceSolver, "extract_effective_range_function", unstable)
    with pytest.raises(ArithmeticError, match="did not converge"):
        f.converged_K(0.1, 1., max_steps=2)


def test_degree_selection_and_guard(monkeypatch):
    # The synthetic calibration below uses a zero background.
    monkeypatch.setattr("tcf_berw.calibration.U0", lambda system, e, omega: np.zeros_like(e))
    E = np.linspace(2., 42., 14) / HB
    x = np.linspace(-1., 1., len(E))
    y = 1 + 0.2 * x**3 + 1e-7 * np.sin(20 * x)
    second = 1 + 0.5 * np.polynomial.chebyshev.chebval(x, [0] * 8 + [1]) + 1e-7 * np.cos(21 * x)
    s = tb.System(L=0, M_R=4.758193725444, Z1Z2=0)
    w = np.repeat([0.01, 0.02], len(E))
    ds = tb.CalibrationData(np.tile(E, 2), w, np.zeros(len(w)), np.r_[y, second])
    c = tb.calibrate(s, np.unique(w), data=ds)
    assert c.fits.cal_degree == "auto"
    assert c.slices.degree == c.fits.degree_used
    assert c.slices.degree[0.01] < c.slices.degree[0.02]
    for freq, values in zip([0.01, 0.02], [y, second]):
        scores = c.fits.cv_scores[freq]
        assert list(scores) == list(range(2, len(E) - 1))
        d = c.slices.degree[freq]
        residuals = []
        for j in range(1, len(E) - 1):
            m = np.arange(len(E)) != j
            fit = np.polynomial.Chebyshev.fit(x[m], values[m], d)
            residuals.append(fit(x[j]) - values[j])
        assert scores[d] == pytest.approx(np.mean(np.square(residuals)), rel=1e-5, abs=1e-22)
    paper = tb.calibrate(s, np.unique(w), data=ds, cal_degree="paper")
    assert paper.cal_min_levels == s.L + 3
    assert paper.slices.degree == c.slices.degree
    assert paper.fits.cv_scores == c.fits.cv_scores
    with pytest.raises(ValueError, match="cal_degree"):
        tb.calibrate(s, np.unique(w), data=ds, cal_degree="legacy")
    with pytest.raises(ValueError, match="cal_degree"):
        tb.calibrate(s, np.unique(w), data=ds, cal_degree="pooled")


def test_dense_calibration_omitted_order():
    E = 0.5 * (np.polynomial.chebyshev.chebpts2(43) + 1)
    U = 1 + 0.01 * np.polynomial.chebyshev.chebval(2 * E - 1, [0] * 31 + [1])
    cs = calerr.CalSlices.build({0.01: (E, U)}, {0.01: 30}, 1., 1.)
    G, _ = calerr.nuisance(cs, [0.37], [0.01], 0., 1., 1e-10)
    assert cs.last_omitted >= 31 and np.linalg.norm(G) > 1e-4
    assert calerr.cross_omega_fit(cs, 1e-10) is not None


def test_calibration_cache_tracks_background(monkeypatch, tmp_path):
    import tcf_berw.background as bg
    monkeypatch.setenv("TCF_BERW_POLE_CACHE", str(tmp_path))
    s = tb.System(L=0, M_R=4.758193725444, Z1Z2=0.)
    args = (s, tb.SeparableCalibration(), 0.01)
    path = ca._cal_path(*args)
    from dataclasses import replace
    assert path != ca._cal_path(replace(s, pole_count=301), *args[1:])
    charged = replace(s, Z1Z2=8)
    assert bg._key(charged, .01) != bg._key(replace(charged, shoot_max_MeV=180.), .01)


@pytest.mark.parametrize("L,zero,positive", [
    (0, -0.368659200773930, -0.368658748437050),
    (2, -0.629942794914136, -0.629946372310344),
    (4, -2.888172785926257, -2.888189753564398),
])
def test_charged_threshold_limit(L, zero, positive):
    # Independent quadratic continuation from -0.0005, -0.001 and -0.002 MeV.
    # At +0.0001 MeV the squared Coulomb normalization underflows in float64.
    f = solver(L, Z=8)
    assert f.extract_effective_range_function(0., 1.) == pytest.approx(zero, rel=3e-12)
    assert f.extract_effective_range_function(1e-4 / HB, 1.) == pytest.approx(positive, rel=3e-12)


def test_rank_and_sparse_cases(monkeypatch):
    # The synthetic calibration below uses a zero background.
    monkeypatch.setattr("tcf_berw.calibration.U0", lambda system, e, omega: np.zeros_like(e))
    with pytest.raises(ValueError, match="distinct"):
        ca._select_degree(np.array([1., 2., 2., 3.]), np.arange(4.), 1)
    s = tb.System(L=2, M_R=4.758193725444, Z1Z2=0)
    levels = np.array([30., 43.]) / HB
    data = tb.CalibrationData(levels, np.full(2, 0.01), np.zeros(2), np.array([2., 4.]))
    with pytest.raises(ValueError, match="required 5 calibration level"):
        tb.calibrate(s, [0.01], data=data)
    c = tb.calibrate(s, [0.01], data=data, cal_min_levels=1)
    assert c.fits.degree_used[0.01] == 1 and not c.fits.cv_scores[0.01]
    assert c.fits.evaluate(levels, 0.01) == pytest.approx([2., 4.])


def test_explicit_grid_retains_reproduction_path():
    s = solver(4)
    grid = ca.FreeSpaceSolver(s.inter, r_max_factor=8., N_GL=80, N_cheb=80)
    assert not grid.automatic
    assert grid.r_max == 8.0
    assert s.automatic
