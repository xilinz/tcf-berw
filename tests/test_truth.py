"""Free-space truth: the package's solvers against independently computed reference values."""
import numpy as np
import pytest

import tcf_berw as tb

M_R = 4.758193725444
# K at 10, 20, 30 MeV (fm^-(2L+1)) from independent solvers of the research study (jitr R-matrix for neutral
# Woods-Saxon, radial ODE for charged local potentials, Nystrom for Perey-Buck), from the final protocol table of that study
REF = {
    ('ws', 0, 0): [-0.2562545412803913, -0.04000174237283, 0.17373752480795895],
    ('ws', 0, 2): [1.2495479253952304, 2.1690543250160124, 3.739342401612577],
    ('ws', 8, 1): [0.2195807270218187, 0.5525671479287623, 1.074679515185078],
    ('gauss', 8, 3): [16.445420749210793, 26.670909458986415, 42.33277889949808],
    ('pb', 0, 1): [0.12927964859944285, 0.4978455128193378, 1.2813162499157633],
}


@pytest.mark.parametrize("key", list(REF))
def test_free_K_reference(key):
    pot, Z, L = key; inter = {"ws": tb.solvers.WoodsSaxon(), "gauss": tb.solvers.Gaussian(), "pb": tb.solvers.PereyBuck()}[pot]
    K = tb.solvers.free_K(inter, tb.System(L=L, M_R=M_R, Z1Z2=Z), [10.0, 20.0, 30.0])
    assert np.allclose(K, REF[key], rtol=1e-9, atol=0.0)


def test_separable_matches_calibration_truth():
    s = tb.System(L=1, M_R=M_R, Z1Z2=8)
    K1 = tb.solvers.free_K(tb.solvers.Separable(R=1.0, lam=1.0), s, [15.0])
    K2 = tb.calibration.free_K_separable(s, tb.SeparableCalibration(), [15.0 / 197.3269804])
    assert K1[0] == pytest.approx(K2[0], rel=1e-13)
