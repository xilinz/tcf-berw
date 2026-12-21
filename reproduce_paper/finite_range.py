"""Finite-range calibration check in Sec. S6. Fit the same neutral Woods-Saxon f-wave levels at each range."""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tcf_berw as tb
from tcf_berw.core.Constants import hbarc as HB


def run(radius, digits=None):
    system = tb.System(L=3, M_R=4.758193725444)
    levels = tb.read_levels(ROOT / "data/levels/ws_Z0_L3.csv")
    # The largest range has at least six in-window levels at only the first 14 frequencies.
    frequencies = np.unique(levels["omega_MeV"])[:14]
    keep = np.isin(levels["omega_MeV"], frequencies)
    levels = {k: v[keep] for k, v in levels.items()}
    w = frequencies / HB
    jobs = int(os.environ.get("JOBS", "5"))
    interaction = tb.SeparableCalibration(R=radius, lam=1., solver="mesh", precision=digits)
    cal = tb.calibrate(system, w, interaction, n_jobs=jobs)
    if len(cal.slices.sl) != len(w) or any(max(x) * HB <= 40 for x, _ in cal.slices.sl.values()):
        raise RuntimeError("Expected all frequencies and one interpolation point above the window on each.")
    result = tb.fit(levels, system, calibration=cal, method="calibration-based", n_jobs=jobs, advice=False)
    exact = tb.solvers.free_K(tb.solvers.WoodsSaxon(), system, result.probes_MeV)
    stats = result.benchmark(exact)
    rows = np.column_stack([result.levels["omega_MeV"], result.levels["E_MeV"]])
    if len(rows) != 133:
        raise RuntimeError("Expected the 133 application levels of the common spectrum.")
    first = cal.slices.sl[min(cal.slices.sl)][0][0]
    return rows, dict(R_fm=radius, digits=digits, n_levels=len(rows), n_frequencies=len(w),
                      first_gap_MeV=(first - 4.5 * w[0]) * HB,
                      energies_MeV=result.probes_MeV.tolist(), K=result.K_probe.tolist(),
                      K_band=result.band_probe.tolist(), **{k: v.tolist() for k, v in stats.items()})


def main():
    reference = None
    results = []
    for radius, digits in [(1.5, None), (1., None), (.5, None), (.5, 50)]:
        rows, result = run(radius, digits)
        if reference is None:
            reference = rows
        np.testing.assert_array_equal(rows, reference)
        print(result, flush=True)
        results.append(result)
    path = ROOT / "reproduce_paper/results/finite_range.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
