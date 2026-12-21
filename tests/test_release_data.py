"""Consistency of the distributed benchmark files, including the source archive."""
import ast
import csv
import json
from pathlib import Path

import numpy as np

import tcf_berw as tb
from tcf_berw.background import _key, _pole_path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reproduce_paper" / "results"


def read_table(filename):
    with (RESULTS / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(filename):
    return json.loads((RESULTS / filename).read_text())


def test_benchmark_folders():
    """Both methods use the same four files per system, with shared summaries at the root."""
    cases = set(read_json("truth.json")["probes"])
    neutral = {case for case in cases if "_Z0_" in case}
    assert (len(cases), len(neutral)) == (40, 15)
    for method, names in (("calibration_based", cases), ("calibration_free", neutral)):
        for case in names:
            for suffix in ("_K.json", "_summary.json", "_curve.csv", "_levels.csv"):
                filename = case + suffix
                assert (RESULTS / method / filename).is_file()
                assert not (RESULTS / filename).exists()
    assert not (RESULTS / "berw").exists()


def test_current_calibration_results():
    table = read_table("table.csv")
    truth = read_json("truth.json")["probes"]
    neutral = read_json("berw_route.json")
    assert {name for name in truth if "_Z0_" in name} == set(neutral)
    assert len(table) == 120 and len(truth) == 40
    for name, reference in truth.items():
        rows = [r for r in table if r["case"] == name]
        summary = read_json(f"calibration_based/{name}_summary.json")
        assert summary["hyper"]["cal_degree"] == "auto"
        for key, values in (("K", summary["K"]), ("band", summary["band"]),
                            ("K_true", reference["K"]), ("E_MeV", summary["probes_MeV"])):
            np.testing.assert_array_equal([float(r[key]) for r in rows], values)
        err = np.abs(np.subtract(summary["K"], reference["K"]))
        for field, values in (("rel_err", err / np.abs(reference["K"])),
                              ("err_over_band", err / summary["band"])):
            np.testing.assert_allclose([float(r[field]) for r in rows], values, atol=2e-16, rtol=1e-12)
            if name in neutral:
                comparison = neutral[name]["calibration_route"]
                assert comparison["n_levels"] == summary["hyper"]["n_levels"]
                np.testing.assert_allclose(comparison[field], values, atol=2e-16, rtol=1e-12)


def test_synthetic_probes():
    rows = read_table("consistency.csv")
    assert len(rows) == 120
    samples = sorted((RESULTS / "consistency").glob("*.json"))
    assert len(samples) == 40
    for path in samples:
        d = json.loads(path.read_text())
        group = [r for r in rows if (r["pot"], int(r["Z1Z2"]), int(r["L"]), int(r["draw"]))
                 == (d["pot"], d["Z"], d["L"], d["draw"])]
        assert [float(r["E_MeV"]) for r in group] == [10., 20., 30.]
        np.testing.assert_allclose([float(r["err_over_band"]) for r in group],
                                   abs(np.subtract(d["K"], d["K_true"])) / d["band"], rtol=1e-12)
        np.testing.assert_allclose([float(r["rel_err"]) for r in group],
                                   abs(np.divide(d["K"], d["K_true"]) - 1.), rtol=1e-12)


def test_documented_coverage():
    rows = read_table("table.csv")
    groups = {
        "Main-text subset": [float(r["err_over_band"]) for r in rows
                             if r["interaction"] != "Gaussian" and int(r["Z1Z2"]) in (0, 8)],
        "Full application set": [float(r["err_over_band"]) for r in rows],
        "Synthetic data": [float(r["err_over_band"]) for r in read_table("consistency.csv")],
        "Neutral calibration-free method": np.concatenate([v["err_over_band"]
                                             for v in read_json("berw_route.json").values()]),
    }
    lines = (ROOT / "docs/VALIDATION.md").read_text(encoding="utf-8").splitlines()
    for label, ratios in groups.items():
        line, = [s for s in lines if s.startswith("| " + label)]
        counts = [int(x) for x in line.strip("|").split("|")[1:]]
        assert counts == [len(ratios)] + [int(np.count_nonzero(np.asarray(ratios) <= n)) for n in (1, 2, 3)]


def test_distributed_poles():
    poles = Path(tb.__file__).parent / "data/poles"
    required = set()
    for file in (ROOT / "data/calibration").glob("L*_Z*_R1.0.npz"):
        wave, charge, _ = file.stem.split("_")
        system = tb.System(L=int(wave[1:]), M_R=4.758193725444, Z1Z2=int(charge[1:]))
        if not system.Z1Z2:
            continue
        with np.load(file) as d:
            frequencies = np.unique(d["omega"])
        for omega in frequencies:
            key, _, _ = _key(system, omega)
            path = poles / Path(_pole_path(key)).name
            required.add(path)
            with np.load(path) as data:
                assert ast.literal_eval(str(data["key"])) == key
                assert len(data["E_n"]) == len(data["residue"]) == system.pole_count
                assert np.all(np.isfinite(data["residue"])) and np.all(np.diff(data["E_n"]) > 0)
    assert len(required) == 306
    assert required == set(poles.glob("*.npz"))


def test_sensitivity_tables():
    baseline = {(row["case"], float(row["E_MeV"])): row for row in read_table("table.csv")}
    fits = read_table("sensitivity/fits.csv")
    indexed = {(row["case"], float(row["E_MeV"]), row["mode"]): row for row in fits}
    assert len(indexed) == len(fits) == 627
    for mode in ("baseline", "medium", "large", "wide"):
        assert {(n, e) for n, e, m in indexed if m == mode} == baseline.keys()
    for (name, energy, mode), row in indexed.items():
        ref = baseline[name, energy]
        k, b = float(row["K"]), float(row["band"])
        k0, b0 = float(ref["K"]), float(ref["band"])
        assert np.isfinite(k) and 0 < b < np.inf
        if mode == "baseline":
            assert (k, b) == (k0, b0)
        np.testing.assert_allclose(
            [float(row[field]) for field in ("shift_max_band", "band_ratio", "err_over_band")],
            [abs(k - k0) / max(b, b0), b / b0, abs(k - float(ref["K_true"])) / b],
            rtol=1e-12)
    refined = read_table("sensitivity/reference_convergence.csv")
    assert len(refined) == len(baseline)
    assert {(row["case"], float(row["E_MeV"])) for row in refined} == baseline.keys()
    for row in refined:
        ref = baseline[row["case"], float(row["E_MeV"])]
        x, y = float(row["K_stored"]), float(row["K_refined"])
        assert x == float(ref["K_true"])
        np.testing.assert_allclose([float(row["rel_change"]), float(row["change_over_band"])],
                                   [abs(x-y) / abs(x), abs(x-y) / float(ref["band"])])
    jack = read_table("sensitivity/jackknife_grid.csv")
    assert len(jack) == 18
    for row in jack:
        energy = float(row["E_MeV"])
        local = float(baseline[row["case"], energy]["band"])
        assert float(row["band_local"]) == local
        assert 0 < float(row["band_full"]) < np.inf
        np.testing.assert_allclose(float(row["ratio"]), float(row["band_full"]) / local)


def test_level_precision_and_window_scan():
    noise = read_table("sensitivity/level_noise.csv")
    assert len(noise) == 255
    assert len({(r["case"], r["epsilon"], r["seed"], r["E_MeV"]) for r in noise}) == len(noise)
    for row in noise:
        k, ref = float(row["K"]), float(row["K_true"])
        np.testing.assert_allclose(float(row["rel_err"]), abs(k-ref) / abs(ref))
    scans = read_table("sensitivity/window_scan.csv")
    assert len(scans) == 120
    fits = read_table("sensitivity/fits.csv")
    for row in scans:
        lo, hi, e = (float(row[k]) for k in ("lo_MeV", "hi_MeV", "E_at_max_MeV"))
        assert lo <= e <= hi
        assert 0 < float(row["min_band_ratio"]) <= float(row["max_band_ratio"]) < np.inf
        probes = [float(f["shift_max_band"]) for f in fits
                  if f["mode"] == row["mode"] and f["case"] == row["case"]
                  and lo <= float(f["E_MeV"]) <= hi]
        assert max(probes, default=0) <= float(row["max_shift"]) + 1e-4

def test_peak_band_comparisons():
    scans = read_table("sensitivity/window_scan.csv")
    extremes = {(row["case"], row["mode"]): row for row in scans
                if float(row["max_band_ratio"]) >= 10}
    peaks = read_table("sensitivity/band_peaks.csv")
    assert len(peaks) == len(extremes) == 7
    for row in peaks:
        scan = extremes[row["case"], row["mode"]]
        assert float(scan["lo_MeV"]) <= float(row["E_MeV"]) <= float(scan["hi_MeV"])
        np.testing.assert_allclose(float(row["band_ratio"]), float(scan["max_band_ratio"]))
        np.testing.assert_allclose(float(row["band_ratio"]), float(row["band"]) / float(row["baseline_band"]))


def test_extended_kappa_grid():
    """The amplitude-grid check uses the original extraction grid and all five extension cases."""
    rows = read_table("sensitivity/fits.csv")
    base = {(r["case"], float(r["E_MeV"])): r for r in rows if r["mode"] == "baseline"}
    ext = {(r["case"], float(r["E_MeV"])): r for r in rows if r["mode"] == "ext3"}
    shifts = {}
    for name in sorted({case for case, _ in ext}):
        result = read_json(f"sensitivity/ext3_kappa/{name}_ext3_kappa.json")
        assert result["kappa_grid"] == [0.1, 1e6, 281]
        assert 10 < result["kappa_ext"] < 1e6
        for energy, k, band in zip(result["E_MeV"], result["K"], result["band"], strict=True):
            key = (name, energy)
            assert result["n_levels"] == int(ext[key]["n_levels"])
            assert result["n_slices"] == int(ext[key]["n_slices"])
            assert np.isfinite(k) and 0 < band < np.inf
            shifts[key] = abs(k - float(base[key]["K"])) / max(band, float(base[key]["band"]))
    assert len(shifts) == 15 and shifts.keys() == ext.keys()
    assert max(shifts, key=shifts.get) == ("ws_Z0_L0", 10.)
    assert round(max(shifts.values()), 2) == 0.89
    assert round(max(float(r["shift_max_band"]) for r in ext.values()), 2) == 0.65
