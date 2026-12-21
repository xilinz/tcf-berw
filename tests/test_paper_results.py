"""Check the benchmark populations and uncertainty propagation in the release data."""
import csv
from pathlib import Path

import numpy as np
import tcf_berw as tb

RESULTS = Path(__file__).resolve().parents[1] / "reproduce_paper" / "results"


def test_phase_band_uses_extracted_function():
    with (RESULTS / "table.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len({r["case"] for r in rows}) == 40
    for case in {r["case"] for r in rows}:
        group = [r for r in rows if r["case"] == case]
        assert [float(r["E_MeV"]) for r in group] == [10, 20, 30]
        k = tb.load_K(str(RESULTS / "calibration_based" / case))
        np.testing.assert_allclose(k.phase_band_deg([10, 20, 30]),
                                   [float(r["phase_band_deg"]) for r in group], atol=2e-12, rtol=0)


def test_coverage_figure_includes_every_interaction(monkeypatch, tmp_path):
    import pytest
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    import shutil
    import runpy
    monkeypatch.chdir(tmp_path)
    base = Path("reproduce_paper/results")
    base.mkdir(parents=True)
    for name in ("table.csv", "truth.json", "consistency.csv"):
        shutil.copyfile(RESULTS / name, base / name)
    ns = runpy.run_path(str(RESULTS.parent / "make_figures.py"))
    fig = ns["fig_band_coverage"]()
    curves = {line.get_label().split(" (")[0]: line.get_xdata()[1:-1]
              for line in fig.axes[0].lines if "(n=" in line.get_label()}
    assert {k: len(v) for k, v in curves.items()} == {
        "Synthetic": 120, "Woods-Saxon": 45, "Gaussian": 30, "Perey-Buck": 45}
    real = np.concatenate([v for k, v in curves.items() if k != "Synthetic"])
    assert [np.count_nonzero(real <= z) for z in (1, 2, 3)] == [117, 120, 120]
    assert [np.count_nonzero(curves["Synthetic"] <= z) for z in (1, 2, 3)] == [111, 120, 120]
    ns["plt"].close(fig)
