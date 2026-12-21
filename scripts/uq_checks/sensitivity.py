"""Recompute an individual sensitivity check using the supplied data.

Run from the repository root, for example
    python scripts/uq_checks/sensitivity.py ws_Z8_L0 large
Results go to uq_checks_out/. The reference files are read-only inputs.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import tcf_berw as tb
from case import FullGrid, WIDE

RESULTS = ROOT / "reproduce_paper/results"
TRUNCATIONS = {"medium": (20, 7), "large": (25, 9)}
WINDOWS = {"ext3": (1, 10, 3), "ext3_kappa": (1, 10, 3), "ext5": (1, 10, 5), "mid": (3, 10, 3),
           "high": (5, 10, 3), "short": (5, 7, 3), "highplain": (5, 10, None)}


def run(name, mode, jobs):
    pot, charge, wave = name.split("_")
    system = tb.System(L=int(wave[1:]), Z1Z2=int(charge[1:]), M_R=4.758193725444)
    energies = np.array([10., 20., 30.])
    if mode == "reference":
        interactions = {"ws": tb.solvers.WoodsSaxon, "gauss": tb.solvers.Gaussian,
                        "pb": tb.solvers.PereyBuck}
        values, info = tb.solvers.free_K(interactions[pot](), system, energies,
                                         tol=1e-11, return_info=True)
        return dict(E_MeV=energies.tolist(), K=values.tolist(), diagnostics=info)

    levels = tb.read_levels(ROOT / "data/levels" / f"{name}.csv")
    options = dict(method="calibration-based", n_jobs=jobs, advice=False)
    lo, hi, extra = WINDOWS.get(mode, (1, 10, 3 if mode == "common" else None))
    if mode in WINDOWS or mode == "common":
        w = np.asarray(levels["omega_MeV"])
        mask = (w >= lo - 1e-6) & (w <= hi + 1e-6)
        levels = {k: np.asarray(v)[mask] for k, v in levels.items()}
    path = ROOT / "data/calibration" / f"{wave}_{charge}_R1.0.npz"
    data = tb.CalibrationData.load(path)
    calibration = tb.calibrate(system, np.unique(data.omega), data=data,
                               cal_min_levels=1 if mode == "sparse" else "L+3",
                               cal_levels_min=None if extra is None else system.L + extra)
    options.update(calibration=calibration, truncation=TRUNCATIONS.get(mode),
                   grid={"wide": WIDE, "jackfull": FullGrid()}.get(mode))
    diagnostics = {}
    if mode == "ext3_kappa":
        # Repeat ext3 with the same logarithmic spacing and a higher amplitude limit.
        # Keep the extraction grid and the two covariance groups unchanged.
        from functools import partial
        from unittest.mock import patch
        from tcf_berw.protocol import calerr

        grid = np.geomspace(0.1, 1e6, 281)
        widened = partial(calerr.cross_omega_fit_groups, kaps=grid)
        with patch.object(calerr, "cross_omega_fit_groups", widened):
            fit = tb.fit(levels, system, **options)
        diagnostics = dict(kappa_grid=[0.1, 1e6, len(grid)],
                           kappa_ext=fit.hyper.get("kappa_ext"),
                           ell_MeV_ext=fit.hyper.get("ell_MeV_ext"))
    elif mode == "common":
        # Diagnostic only. Keep the degree, maps and data fixed, changing the grouping.
        from unittest.mock import patch
        with patch.object(type(calibration.slices), "group", lambda self, w: 0):
            fit = tb.fit(levels, system, **options)
    else:
        fit = tb.fit(levels, system, **options)
    return dict(E_MeV=energies.tolist(), K=fit.K_free(energies).tolist(),
                band=fit.band(energies).tolist(), key=list(fit.selection.key),
                n_levels=fit.hyper["n_levels"], n_slices=fit.hyper["n_slices"],
                n_reselected=fit.selection.n_reselected, **diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(json.loads((RESULTS / "truth.json").read_text())["probes"]))
    parser.add_argument("mode", choices=["reference", "baseline", "wide", "jackfull",
                                         "sparse", "common", *TRUNCATIONS, *WINDOWS])
    parser.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", "5")))
    args = parser.parse_args()
    result = run(args.name, args.mode, args.jobs)
    dest = ROOT / "uq_checks_out" / f"sensitivity/{args.name}_{args.mode}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2, default=float))
    print(dest)
