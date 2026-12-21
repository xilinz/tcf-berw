"""Test the response of the quick fit to independent relative level errors.

Run from a source checkout. Writes uq_checks_out/level_noise.csv.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import tcf_berw as tb


def rows():
    truth = json.loads((ROOT / "reproduce_paper/results/truth.json").read_text())["probes"]
    for name in ("ws_Z0_L0", "ws_Z8_L0", "ws_Z0_L2", "pb_Z8_L2", "ws_Z8_L4"):
        _, charge, wave = name.split("_")
        system = tb.System(L=int(wave[1:]), M_R=4.758193725444, Z1Z2=int(charge[1:]))
        data = tb.CalibrationData.load(ROOT / f"data/calibration/{wave}_{charge}_R1.0.npz")
        cal = tb.calibrate(system, np.unique(data.omega), data=data, cal_min_levels="L+3")
        levels = tb.read_levels(ROOT / f"data/levels/{name}.csv")
        base = np.asarray(levels["E_MeV"], float)
        for eps in (0., 1e-12, 1e-10, 1e-8, 1e-6):
            for seed in range(4 if eps else 1):
                # Pair the draws at different noise amplitudes.
                errors = np.random.default_rng(seed).standard_normal(len(base))
                inputs = dict(omega_MeV=levels["omega_MeV"], E_MeV=base * (1 + eps * errors))
                fit = tb.fit(inputs, system, method="calibration-based", calibration=cal,
                             order="auto", advice=False)
                for energy, k, ref in zip((10., 20., 30.), fit.K_probe, truth[name]["K"]):
                    yield name, eps, seed, energy, k, ref, abs(k - ref) / abs(ref)


if __name__ == "__main__":
    output = ROOT / "uq_checks_out/level_noise.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "epsilon", "seed", "E_MeV", "K", "K_true", "rel_err"))
        writer.writerows(rows())
    print(output)
