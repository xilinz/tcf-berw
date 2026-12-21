"""Input validation, command-line diagnostics and benchmark settings."""
import json
from pathlib import Path

import numpy as np
import pytest

import tcf_berw as tb
from tcf_berw.cli import main
from conftest import DATA


@pytest.mark.parametrize("L,mass", [(1.7, 939), (-1, 939), (True, 939), (1, 0), (0, np.nan)])
def test_invalid_system(L, mass):
    with pytest.raises(ValueError):
        tb.System.from_mass(L, mass)


def test_input_table(tmp_path):
    f = tmp_path / "levels.csv"
    f.write_text("\ufeffomega_MeV, E_MeV\n1,-2\n", encoding="utf-8")
    assert tb.read_levels(f)["E_MeV"][0] == -2
    for item in ["1,NaN", "0,2", "-1,3", "1,inf", "1,x"]:
        f.write_text("omega_MeV,E_MeV\n" + item + "\n")
        with pytest.raises(ValueError, match="row 2"):
            tb.read_levels(f)
    f.write_text("omega,E_MeV\n1,2\n")
    with pytest.raises(ValueError, match="omega_MeV"):
        tb.read_levels(f)


def test_spectrum_rows():
    system = tb.System.from_mass(0, 938.92)
    levels = tb.read_levels(Path(DATA) / "levels/ws_Z0_L0.csv")
    with pytest.raises(ValueError, match="equal lengths"):
        tb.prepare(dict(levels, E_MeV=[1.]), system)
    with pytest.warns(tb.TCFBERWWarning, match="repeated"):
        tb.prepare({k: np.append(v, v[0]) for k, v in levels.items()}, system)
    levels["E_MeV"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        tb.prepare(levels, system)


def test_cli(capsys, tmp_path):
    args = ["fit", str(Path(DATA) / "levels/ws_Z0_L0.csv"), "--L", "0", "--mass", "938.92"]
    for options in [["--cal-degree", "auto", "--estimate"], ["--order", "3"],
                    ["--method", "calibration-based", "--cal-min-levels", "3", "--cal-levels-min", "2", "--estimate"],
                    ["--scan", "1x0", "--method", "calibration-based", "--match-cal"],
                    ["--cal-degree", "paper", "--cal-min-levels", "1"],
                    ["--cal-degree", "paper", "--method", "calibration-free"]]:
        with pytest.raises(SystemExit) as error:
            main(args + options)
        assert error.value.code == 2
        assert "error:" in capsys.readouterr().err
    # L=0 requires three in-window levels unless explicitly relaxed.
    options = ["--method", "calibration-based", "--cal-levels-min", "2", "--estimate"]
    with pytest.raises(SystemExit) as error:
        main(args + options)
    assert error.value.code == 2
    assert "must be at least 3" in capsys.readouterr().err
    main(args + options + ["--cal-min-levels", "1"])
    assert json.loads(capsys.readouterr().out)["method"] == "calibration-based"
    main(args + ["--cal-degree", "paper", "--estimate"])
    assert json.loads(capsys.readouterr().out)["method"] == "calibration-based"
    prefix = tmp_path / "fit"
    main(args + ["--order", "auto", "--out", str(prefix)])
    for text in [capsys.readouterr().out, (tmp_path / "fit_summary.json").read_text()]:
        assert json.loads(text, parse_constant=pytest.fail)["band"] == [None] * 3
    assert np.isfinite(tb.load_K(prefix)([10.])).all()


@pytest.mark.parametrize("Z", [0, 8])
def test_paper_settings(Z):
    system = tb.System(L=2, M_R=4.758193725444, Z1Z2=Z)
    with np.load(Path(DATA) / f"calibration/L2_Z{Z}_R1.0.npz") as d:
        data = tb.CalibrationData(d["E"], d["omega"], d["U0"], d["K_exact"])
        omega = np.unique(d["omega"])
    paper = tb.calibrate(system, omega, data=data, cal_degree="paper")
    explicit = tb.calibrate(system, omega, data=data, cal_degree="auto", cal_min_levels="L+3")
    default = tb.calibrate(system, omega, data=data)
    assert default.cal_min_levels == paper.cal_min_levels == explicit.cal_min_levels == 5
    assert default.dropped_MeV == paper.dropped_MeV == explicit.dropped_MeV
    assert default.fits.degree_used == paper.fits.degree_used == explicit.fits.degree_used
    assert default.fits.cv_scores == paper.fits.cv_scores == explicit.fits.cv_scores
