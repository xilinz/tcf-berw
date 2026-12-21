"""Compute the effective number of fitted coefficients in Supplemental Sec. S3.3.

Run from the checkout root. Each calculation holds the selected settings
(including the amplitude scale) fixed when taking the trace.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from threadpoolctl import threadpool_limits

import tcf_berw as tb
from tcf_berw.protocol import fit as protocol


def effective_count(name):
    _, charge, wave = name.split("_")
    system = tb.System(L=int(wave[1:]), M_R=4.758193725444, Z1Z2=int(charge[1:]))
    data = tb.CalibrationData.load(f"data/calibration/{wave}_{charge}_R1.0.npz")
    cal = tb.calibrate(system, np.unique(data.omega), data=data, cal_min_levels="L+3")
    p = tb.prepare(tb.read_levels(f"data/levels/{name}.csv"), system,
                   calibration=cal, method="calibration-based")
    saved = Path("reproduce_paper/results/calibration_based") / f"{name}_summary.json"
    settings = json.loads(saved.read_text())["hyper"]
    grid = protocol.Grid()
    key = tuple(list(values).index(settings[label]) for values, label in
                zip((grid.J, grid.lA, grid.r, grid.rho), ("J", "A_step", "r", "rho")))
    ctx = protocol.Context(p.G, p.D0, p.F, p.R, p.omega, p.terms, grid)
    ctx.held = []
    whiten, X, _, _ = ctx.setup(key[0])
    _, P = protocol.ridge(whiten, X, p.F, p.R, ctx.reg, ctx.sd(key))
    # P P^T is the coefficient covariance. Trace(X P P^T X^T) = ||X P||_F^2.
    return float(np.sum((X @ P)**2))


if __name__ == "__main__":
    names = sorted(json.loads(Path("reproduce_paper/results/truth.json").read_text())["probes"])
    with threadpool_limits(1):
        counts = [effective_count(name) for name in names]
    for name, value in zip(names, counts):
        print(name, f"{value:.4f}")
    print(f"Median {np.median(counts):.1f}, range {min(counts):.1f} to {max(counts):.1f}")
