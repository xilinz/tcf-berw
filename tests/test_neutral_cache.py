"""A neutral calculation must give the same result regardless of earlier fits."""
import numpy as np
import tcf_berw as tb
import tcf_berw.background as bg


def test_neutral_poles_keep_exact_frequency(monkeypatch):
    system = tb.System(L=1, M_R=4.758193725444, Z1Z2=0)
    omega = 0.03
    adjacent = np.nextafter(omega, np.inf)
    assert round(omega, 12) == round(adjacent, 12)
    monkeypatch.setattr(bg, "_MEM", {})
    reference = bg.background(system, omega)
    bg._MEM.clear()
    other = bg.background(system, adjacent)
    actual = bg.background(system, omega)
    assert other.inter.omega == adjacent
    assert actual.inter.omega == omega
    assert actual is bg.background(system, omega)
    np.testing.assert_array_equal(actual.E_n_list, reference.E_n_list)
    np.testing.assert_array_equal(actual.residue_list, reference.residue_list)
