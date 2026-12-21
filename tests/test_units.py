"""Fast checks of the building blocks."""
import numpy as np
import pytest

import tcf_berw as tb
from tcf_berw.core.Constants import hbarc as HB, alpha_EM
from tcf_berw.kfunc import K_from_tan_delta, delta_from_K

M_R = 4.758193725444


def test_system_variables():
    s = tb.System(L=2, M_R=M_R, Z1Z2=8)
    assert s.mu == 3 and s.alpha_c == pytest.approx(8 * alpha_EM)
    assert s.scale == 1.0
    assert s.Q_E(40.0 / HB) == pytest.approx(s.q_max, rel=1e-12)
    assert s.Q_E(40.0 / HB) == pytest.approx(2 * M_R * 40.0 / HB, rel=1e-14)      # k^2 at E_cap (fm^-2)
    w = 3.0 / HB
    assert s.Q_om(w) == pytest.approx((M_R * w) ** 2)
    assert tb.System.from_mass(0, 469.45).M_R == pytest.approx(469.45 / HB)


@pytest.mark.parametrize("L", range(5))
@pytest.mark.parametrize("Z", [0, 8])
def test_K_delta_round_trip(L, Z):
    E = 20.0 / HB; k = np.sqrt(2 * M_R * E); delta = 0.37
    K = K_from_tan_delta(L, M_R, Z * alpha_EM, k, np.tan(delta))
    assert delta_from_K(K, E, L, M_R, Z * alpha_EM)[0] == pytest.approx(delta, abs=1e-12)


def test_harmonic_oscillator_levels():
    s = tb.System(L=1, M_R=M_R); free = tb.solvers.Local(V=lambda r: 0.0 * np.asarray(r))
    ev = tb.solvers.trapped_levels(free, s, 2.0, E_max_MeV=15.0)
    assert np.allclose(ev, 2.0 * (2 * np.arange(len(ev)) + 1 + 1.5), rtol=1e-9)


@pytest.mark.parametrize("L,Z", [(0, 0), (1, 0), pytest.param(0, 8, marks=pytest.mark.slow)])
def test_green_levels_match_mesh(L, Z):
    """The Green's-function separable level solver reproduces the converged Lagrange-mesh levels."""
    from tcf_berw.background import background
    from tcf_berw.core.separable import SeparableInteraction
    from tcf_berw.core.trapped import TrappedStateSolver
    from tcf_berw.core.separable_green import levels
    from tcf_berw.core.Constants import hbarc as HB
    s = tb.System(L=L, M_R=4.758193725444, Z1Z2=Z); w = 5.0 / HB; R, lam = 0.3, -1.0
    e_g = levels(s.M_R, L, s.alpha_c, w, R, lam, background(s, w).E_n_list, 44.0 / HB)
    inter = SeparableInteraction(M_R=s.M_R, alpha_c=s.alpha_c, omega=w, l_ang=L, R_range=R)
    e_m = np.sort(TrappedStateSolver(inter).get_direct_spectrum(lambda_coup=lam, num_states=12, rtol=1e-10, verbose=False))
    e_m = e_m[(e_m > 0) & (e_m < 44.0 / HB)]
    assert len(e_g) == len(e_m) >= 3
    assert np.max(np.abs(e_g / e_m - 1)) < 1e-10
