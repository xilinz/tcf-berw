"""Regression tests for the pre-release audit findings."""
from dataclasses import replace
from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import erf

import tcf_berw as tb
from tcf_berw import background
from tcf_berw.cli import main
from tcf_berw.solvers.free import _local_K
from tcf_berw.core.Constants import hbarc


@pytest.mark.parametrize("field,value", [
    ("L", 0), ("M_R", 2.5), ("Z1Z2", 4), ("E_cap_MeV", 35),
])
def test_incompatible_calibration_rejected_before_background(field, value, monkeypatch):
    system = tb.System.from_mass(1, 938.92, Z1Z2=8)
    calibration = SimpleNamespace(system=replace(system, **{field: value}))
    levels = dict(omega_MeV=[1, 2, 3], E_MeV=[4, 5, 6])

    def unexpected(*args, **kwargs):
        pytest.fail("background computation started before calibration validation")

    monkeypatch.setattr(background, "precompute", unexpected)
    with pytest.raises(ValueError, match=rf"calibration system does not match.*{field}"):
        tb.fit(levels, system, calibration=calibration, order="auto", advice=False)


@pytest.mark.parametrize("coulomb", ["erf", "callable"])
def test_local_matching_includes_finite_charge_tail(coulomb):
    system = tb.System.from_mass(0, 620.0, Z1Z2=4)
    if coulomb == "callable":
        coulomb = lambda r: 4 * tb.solvers.E2_MEV_FM * erf(r / (6 * sqrt(0.4))) / r
    potential = tb.solvers.Local(lambda r: np.zeros_like(r), coulomb=coulomb, R_coul=6.0)
    value = tb.solvers.free_K(potential, system, [5.0])[0]
    expanded = _local_K(potential, system.M_R, 0, system.alpha_c, 5.0 / hbarc, r_match=28.0)
    # Independently integrated radial solution matched to Coulomb waves.
    assert value == pytest.approx(1.527224028902, rel=1e-9)
    assert value == pytest.approx(expanded, rel=1e-10)


@pytest.mark.parametrize("truncation", [(2, 1), (15, 6)])
def test_quick_fit_ignores_repeated_bases(truncation):
    from conftest import DATA
    from pathlib import Path

    levels = tb.read_levels(Path(DATA) / "levels/ws_Z0_L4.csv")
    system = tb.System(4, 4.758193725444)
    options = dict(order="auto", truncation=truncation, method="calibration-free", advice=False)
    result = tb.fit(levels, system, **options)
    quick = result.hyper["quick"]
    assert quick["order"] in quick["distinct_orders"]
    if truncation == (2, 1):
        assert quick["order_sensitivity"] is None
    else:
        assert 30 in quick["orders_scanned"] and 30 not in quick["distinct_orders"]
        assert quick["order_sensitivity"] > 0
        penultimate = tb.fit(levels, system, **(options | {"order": 28}))
        last = tb.fit(levels, system, **(options | {"order": 30}))
        np.testing.assert_array_equal(last.K_probe, penultimate.K_probe)
        assert last.hyper["quick"]["order_sensitivity"] == penultimate.hyper["quick"]["order_sensitivity"]


def test_cli_creates_output_directory(tmp_path):
    from conftest import DATA
    from pathlib import Path

    prefix = tmp_path / "new" / "nested" / "case"
    main(["fit", str(Path(DATA) / "levels/ws_Z0_L0.csv"), "--L", "0", "--mass", "938.92",
          "--method", "calibration-free", "--order", "auto", "--out", str(prefix)])
    assert prefix.with_name("case_summary.json").is_file()
    assert np.isfinite(tb.load_K(prefix)([10.0, 20.0, 30.0])).all()
