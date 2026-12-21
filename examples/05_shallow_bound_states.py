"""Low-energy scattering and a shallow neutral S wave (Supplement S6.6).

Run from a source checkout. The default reads the saved fits. Use --refit
to match the calibration to the trapped spectrum and repeat both searches.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import tcf_berw as tb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"reproduce_paper"))
from shallow_bound_references import DATA, PROBES, binding_energy, interaction
from shallow_bound_states import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    case = "ws_Z0_L0"
    folder = DATA/case
    system, _ = interaction(case)
    with np.load(folder/"levels.npz") as z:
        levels = {key: z[key] for key in ("omega_MeV", "E_MeV")}
    if args.refit:
        cal = tb.match_calibration(levels, system)
        print("Matched strength", cal.lam)
    for mode in ("positive", "full"):
        if args.refit:
            mask = levels["E_MeV"] > 0 if mode == "positive" else slice(None)
            table = {k: v[mask] for k, v in levels.items()}
            fit = tb.fit(table, system, cal=cal, method="calibration-based",
                         cal_min_levels="L+3", n_jobs=args.jobs)
            free = fit.free
        else:
            free = tb.FreeK.from_dict(read(folder/f"{mode}_151.json")["free"])
        B, width = binding_energy(free)
        label = "Positive-energy levels only" if mode == "positive" else "Positive- and negative-energy levels"
        print(f"{label}, B = {B:.9f} MeV, jackknife width = {width*1e6:.3g} eV")
        for E, phase, band in zip(PROBES, free.phase_deg(PROBES), free.phase_band_deg(PROBES)):
            print(f"  E = {E:g} MeV, phase = {phase:.9f} deg, width = {band:.3g} deg")


if __name__ == "__main__":
    main()

