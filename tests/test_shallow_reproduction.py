"""Check the shallow-state data and figure against the fitted amplitudes."""
import csv
from pathlib import Path
import sys

import numpy as np
import pytest

import tcf_berw as tb
from tcf_berw.background import background, _key, _pole_path

SCRIPTS = Path(__file__).resolve().parents[1]/"reproduce_paper"
sys.path.insert(0, str(SCRIPTS))
from shallow_bound_references import CASES, DATA, binding_energy, interaction, reference
from shallow_bound_states import phase_errors, read


def rows(name):
    with (DATA/name).open() as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("case", CASES)
def test_shallow_references(case):
    stored = read(DATA/case/"reference.json")
    computed = reference(case)
    np.testing.assert_allclose(computed["B_MeV"], stored["B_MeV"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(computed["K"], stored["K"], rtol=1e-9, atol=1e-13)


@pytest.mark.filterwarnings("ignore::tcf_berw.alerts.ExtrapolationWarning")
def test_paired_extractions():
    phases = rows("phase_shifts.csv")
    fits = rows("binding_energies.csv")
    assert len(phases) == 24 and len(fits) == 8
    counts = dict(zip(CASES, [(320,34,56), (242,35,35), (243,45,45)]))
    expected = {(case, n, mode) for case in CASES for n in ([151,301] if case == CASES[2] else [151])
                for mode in ["positive","full"]}
    for row in fits:
        case, n, mode = row["case"], int(row["poles"]), row["mode"]
        expected.remove((case,n,mode))
        num, neg, freq = counts[case]
        model = read(DATA/case/f"{mode}_{n}.json")
        assert int(row["levels"]) == model["levels"] == num + (neg if mode == "full" else 0)
        free = tb.FreeK.from_dict(model["free"])
        assert len(free.cj) == len(model["repkeys"]) == freq
        ref = read(DATA/case/"reference.json")
        err = phase_errors(free,ref)
        entries = [r for r in phases if all(r[k] == row[k] for k in ["case","poles","mode"])]
        np.testing.assert_allclose([float(r["error_deg"]) for r in entries], err, atol=1e-12)
        np.testing.assert_allclose([float(r["band_deg"]) for r in entries], free.phase_band_deg(ref["E_MeV"]), atol=1e-12)
        np.testing.assert_allclose(float(row["phase_rms_deg"]), np.sqrt(np.mean(err**2)), atol=1e-12)
        B, width = binding_energy(free)
        np.testing.assert_allclose(B, float(row["B_MeV"]), rtol=0, atol=1e-11)
        np.testing.assert_allclose(width*1e6, float(row["band_eV"]), atol=2e-5)
        np.testing.assert_allclose((B-ref["B_MeV"][-1])*1e6, float(row["error_eV"]), atol=2e-5)
    assert not expected


def test_extended_poles_and_crossover():
    case = CASES[2]
    base,_ = interaction(case)
    more,_ = interaction(case,301)
    with np.load(DATA/case/"calibration.npz") as data:
        ws = np.unique(data["omega"])
    assert len(ws) == 45
    for w in ws:
        old = background(base,w)
        key = _key(more,w)[0]
        with np.load(DATA/case/"poles"/Path(_pole_path(key)).name) as z:
            assert str(z["key"]) == repr(key)
            assert z["E_n"].shape == z["residue"].shape == (301,)
            assert (np.diff(z["E_n"]) > 0).all()
            np.testing.assert_array_equal(z["E_n"][:151], old.E_n_list)
            np.testing.assert_array_equal(z["residue"][:151], old.residue_list)
    vals = {(r["poles"],r["selection_poles"]):float(r["phase_rms_deg"])
            for r in rows("pole_convergence.csv") if r["mode"] == "full"}
    np.testing.assert_allclose(vals["301","151"], 6.07e-9, rtol=.005)
    assert vals["301","301"] > 8*vals["301","151"]
    with np.load(DATA/CASES[0]/"levels.npz") as z:
        w = z["omega_MeV"][z["branch"]]
        E = z["E_MeV"][z["branch"]]
        assert w[E<0].max() < 4.93 < w[E>0].min()

