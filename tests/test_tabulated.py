"""Tabulated potentials (tcf_berw.solvers): a Woods-Saxon / Perey-Buck table on the Gauss-Legendre nodes reproduces
the analytic interaction's levels and free-space K."""
import numpy as np
import pytest

import tcf_berw as tb
from tcf_berw.core.nonlocal_potential import nystrom_free_space_K, pb_kernel_nat, pb_radial_kernel_MeV_per_fm as pbk
from tcf_berw.core.Constants import hbarc as HB

S = tb.solvers


def test_table_interpolant_exact_at_nodes_and_zero_beyond():
    r = S.potential_mesh(100, 20.0); ws = S.WoodsSaxon()
    t = S.Tabulated(r, ws.V(r))
    assert "Gauss-Legendre" in t.name
    assert np.allclose(t.V(r), ws.V(r), rtol=0, atol=1e-13)
    q = np.linspace(0.0, 19.9, 200)
    assert np.max(np.abs(t.V(q) - ws.V(q))) < 1e-9
    assert np.all(t.V(np.array([20.5, 30.0])) == 0.0)
    assert "spline" in S.Tabulated(np.linspace(0, 20, 201), ws.V(np.linspace(0, 20, 201))).name


def test_table_warns_on_untruncated_tail():
    r = S.potential_mesh(60, 5.0)
    with pytest.warns(tb.TCFBERWWarning, match="cut to zero"):
        S.Tabulated(r, S.WoodsSaxon().V(r))


@pytest.mark.parametrize("Z", [0, 8])
def test_local_table_K_and_levels(Z):
    sy = tb.System.from_mass(L=0, mass_MeV=469.45, Z1Z2=Z); ws = S.WoodsSaxon()
    r = S.potential_mesh(120, 20.0); t = S.Tabulated(r, ws.V(r))
    E = [5.0, 20.0, 35.0]
    assert np.max(np.abs(S.free_K(t, sy, E) / S.free_K(ws, sy, E) - 1)) < 1e-11
    assert np.max(np.abs(S.trapped_levels(t, sy, 4.0) / S.trapped_levels(ws, sy, 4.0) - 1)) < 5e-10


@pytest.mark.parametrize("L,Z", [(0, 8), (2, 0), (4, 8)])
def test_nonlocal_table_K_matches_analytic_kernel(L, Z):
    sy = tb.System.from_mass(L=L, mass_MeV=469.45, Z1Z2=Z); E = np.array([5.0, 20.0, 35.0])
    r = S.potential_mesh(120, 20.0); t = S.TabulatedNonlocal(r, pbk(r[:, None], r[None, :], L, 71.0, 1.5, 0.5, 0.85))
    K_ref = nystrom_free_space_K(sy.M_R, L, E / HB, pb_kernel_nat(L, 71.0, 1.5, 0.5, 0.85), Z1Z2=Z, r_max=20.0,
                                 panel=0.5, n_per=12, r_match=24.0)[1]
    assert np.max(np.abs(S.free_K(t, sy, E) / K_ref - 1)) < 1e-11


@pytest.mark.parametrize("Z,L", [(8, 4), (0, 4), (8, 0)])
def test_local_K_independent_of_matching_radius(Z, L):
    from tcf_berw.solvers.free import _local_K
    from tcf_berw.core.Constants import alpha_EM
    ws = S.WoodsSaxon(); sy = tb.System.from_mass(L=L, mass_MeV=938.92, Z1Z2=Z)
    for E in (0.5, 5.0, 30.0):
        K = [_local_K(ws, sy.M_R, L, Z * alpha_EM, E / HB, r_match=a) for a in (35.0, 45.0, 60.0)]
        assert np.max(np.abs(np.array(K) / K[0] - 1)) < (1e-9 if E < 1 else 1e-11)


def _fixed_mesh_levels(pot, sy, omega_MeV=4.0, N=400, r_box=60.0):
    from tcf_berw.solvers.levels import _trap
    from tcf_berw.core.trapped import TrappedStateSolver
    trap, _ = _trap(pot, sy, omega_MeV / HB)
    ev = np.sort(TrappedStateSolver(trap).get_direct_spectrum(lambda_coup=1.0, r_box=r_box, N_box=N)) * HB
    return ev[ev > 0][:4]


@pytest.mark.parametrize("L,Z", [(0, 0), (0, 8), (1, 8), (2, 0), (4, 8)])
def test_nonlocal_table_kernel_finite_at_origin(L, Z):
    """A kernel ~ (r r')^L (finite at the origin for L = 0, as in some R-matrix inputs) is tabulated as faithfully as
    one ~ (r r')^(L+1): levels and K from the table match the exact function (the table is interpolated directly)."""
    sy = tb.System(L=L, M_R=4.758193725444, Z1Z2=float(Z))
    f = lambda x, y: -60.0 * (x * y) ** L * np.exp(-(x ** 2 + y ** 2) / (2 * 1.2 ** 2))
    r = S.potential_mesh(120, 20.0); x, y = np.meshgrid(r, r, indexing="ij")
    exact, table = S.Nonlocal(kernel=f, r_max=20.0), S.TabulatedNonlocal(r, f(x, y))
    assert np.max(np.abs(_fixed_mesh_levels(table, sy) / _fixed_mesh_levels(exact, sy) - 1)) < 1e-10
    E = [2.0, 10.0, 30.0]
    assert np.max(np.abs(S.free_K(table, sy, E) / S.free_K(exact, sy, E) - 1)) < 1e-10


def test_tables_must_be_finite():
    r = S.potential_mesh(20, 10.0)
    V = np.zeros((20, 20)); V[3, 5] = V[5, 3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        S.TabulatedNonlocal(r, V)
    with pytest.raises(ValueError, match="non-finite"):
        S.Tabulated(r, np.full(20, np.inf))


def test_coulomb_forms_are_point_and_erf():
    from tcf_berw.core.coulomb_forms import COULOMB_FORMS, v_coulomb
    assert COULOMB_FORMS == ("point", "erf")
    with pytest.raises(ValueError):
        v_coulomb(1.0, 0.05, "sphere", 1.5)


@pytest.mark.parametrize("which", ["local", "nonlocal"])
def test_coulomb_given_as_function_matches_named_forms(which):
    """coulomb= accepts the full Coulomb potential V_C(r) in MeV; the erf and point forms written as functions
    reproduce the named forms (levels and K), for local and nonlocal interactions."""
    from scipy.special import erf
    from tcf_berw.core.Constants import alpha_EM
    sy = tb.System(L=1, M_R=4.758193725444, Z1Z2=8.0); a = 8 * alpha_EM * HB; b = np.sqrt(0.4) * 1.5
    forms = {"erf": lambda r: a * erf(np.asarray(r) / b) / np.asarray(r), "point": lambda r: a / np.asarray(r)}
    mk = (lambda c: S.WoodsSaxon(coulomb=c)) if which == "local" else (lambda c: S.PereyBuck(coulomb=c))
    for name, fn in forms.items():
        assert np.max(np.abs(S.trapped_levels(mk(fn), sy, 4.0) / S.trapped_levels(mk(name), sy, 4.0) - 1)) < 1e-12
        E = [2.0, 10.0, 30.0]
        assert np.max(np.abs(S.free_K(mk(fn), sy, E) / S.free_K(mk(name), sy, E) - 1)) < 1e-12


def test_coulomb_function_with_wrong_charge_warns():
    from scipy.special import erf
    from tcf_berw.core.Constants import alpha_EM
    sy = tb.System(L=0, M_R=4.758193725444, Z1Z2=8.0); a = 4 * alpha_EM * HB
    with pytest.warns(tb.TCFBERWWarning, match="deviates from Z1Z2"):
        S.free_K(S.WoodsSaxon(coulomb=lambda r: a * erf(np.asarray(r)) / np.asarray(r)), sy, [10.0])
