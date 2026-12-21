"""Reproduce the paired scattering extractions of Supplemental Sec. S6.6."""
import argparse
import csv
import json

import numpy as np
from threadpoolctl import threadpool_limits

import tcf_berw as tb
from tcf_berw.background import U0
from tcf_berw.calibration import HB, calibration_levels, merge_omegas
from tcf_berw.protocol import fit as protocol
from shallow_bound_references import CASES, DATA, ROOT, binding_energy, interaction


def read(path):
    return json.loads(path.read_text())


def inputs(case, jobs):
    """Generate the complete spectra, matching once before the split by sign."""
    system, potential = interaction(case)
    source = tb.read_levels(ROOT.parent/"data"/"levels"/(case+".csv"))
    frequencies = np.unique(merge_omegas(source["omega_MeV"]))
    levels = []
    for w in frequencies:
        if case == CASES[2]:
            # Preserve the 243 positive energies of the original benchmark.
            mask = np.isclose(source["omega_MeV"], w, rtol=1e-9, atol=0)
            negative = tb.solvers.trapped_levels(potential, system, w, E_max_MeV=0.)
            levels.append(np.sort(np.r_[negative, source["E_MeV"][mask]]))
        else:
            levels.append(tb.solvers.trapped_levels(potential, system, w, E_max_MeV=40.))
    table = dict(omega_MeV=np.repeat(frequencies, list(map(len, levels))),
                 E_MeV=np.concatenate(levels))
    cal = tb.match_calibration(table, system)
    data = calibration_levels(system, cal, frequencies/HB, n_jobs=jobs)
    folder = DATA/case
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder/"levels.npz", **table, branch=np.concatenate([np.arange(len(x)) == 0 for x in levels]))
    data.save(folder/"calibration.npz")
    (folder/"strength.json").write_text(json.dumps(dict(R_fm=cal.R, lam=cal.lam), indent=2)+"\n")


def prepare(case, poles, mode):
    """Use the same auxiliary data and cutoff for both selections of application levels."""
    system, _ = interaction(case, poles)
    folder = DATA/case
    spec = read(folder/"strength.json")
    cal = tb.SeparableCalibration(spec["R_fm"], spec["lam"])
    data = tb.CalibrationData.load(folder/"calibration.npz")
    ws = np.unique(data.omega)
    if poles != 151:
        # Rebuild the ordinary table for this pole count without retaining old metadata.
        data = tb.CalibrationData(data.E, data.omega, np.empty_like(data.U0), data.K_exact)
        for w in ws:
            mask = data.omega == w
            data.U0[mask] = U0(system, data.E[mask], w)
    aux = tb.calibrate(system, ws, cal=cal, data=data, cal_min_levels="L+3")
    with np.load(folder/"levels.npz") as z:
        keep = z["E_MeV"] > 0 if mode == "positive" else slice(None)
        table = {key: z[key][keep] for key in ("omega_MeV", "E_MeV")}
    return tb.prepare(table, system, calibration=aux, method="calibration-based")


def at_indices(p, indices, deletions=False):
    """Refit at given grid indices. Optionally replay every archived jackknife choice."""
    args = p.G, p.D0, p.F, p.R, p.omega, p.terms, protocol.Grid()
    ctx = protocol.Context(*args)
    key = tuple(indices["key"])
    selected = np.array([b == 0 for a, b in p.terms])
    c = ctx.fit(key)[0][selected]
    reps = []
    if deletions:
        for w, k in zip(np.unique(p.omega), indices["repkeys"], strict=True):
            reduced = protocol.Context(*args, keep=np.abs(p.omega-w) > protocol.SAME*abs(w))
            reps.append(reduced.fit(tuple(k))[0][selected])
    return c, np.array(reps), ctx.loss(key)


def run(case, poles, action, jobs):
    for mode in ("positive", "full"):
        path = DATA/case/f"{mode}_{poles}.json"
        p = prepare(case, poles, mode)
        if action == "replay":
            saved = read(path)
            c, reps, loss = at_indices(p, saved, deletions=True)
            free = tb.FreeK.from_dict(saved["free"])
            np.testing.assert_allclose(loss, saved["loss"], rtol=1e-6)
            np.testing.assert_allclose(c, free.c, rtol=1e-6, atol=1e-12)
            np.testing.assert_allclose(reps, free.cj, rtol=1e-6, atol=1e-12)
        else:
            result = tb.solve(p, n_jobs=jobs)
            sel = result.selection
            saved = dict(key=sel.key, repkeys=sel.rep_keys, levels=len(p.E),
                         slices=len(np.unique(p.omega)), loss=sel.loss, free=result.free.to_dict())
            path.write_text(json.dumps(saved, indent=1, default=float, allow_nan=False)+"\n")
        print(case, poles, mode, saved["levels"], saved["key"], flush=True)


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def phase_errors(free, reference):
    E = np.array(reference["E_MeV"])
    return (free.phase_deg(E)-free.phase_deg(E, np.array(reference["K"]))+90) % 180-90


def collect():
    """Compare against independent continuum references only after fitting."""
    phases, binding = [], []
    for case in CASES:
        ref = read(DATA/case/"reference.json")
        for n in ([151, 301] if case == CASES[2] else [151]):
            for mode in ("positive", "full"):
                fit = read(DATA/case/f"{mode}_{n}.json")
                free = tb.FreeK.from_dict(fit["free"])
                labels = dict(case=case, poles=n, mode=mode)
                shift = phase_errors(free, ref)
                for energy, error, band in zip(ref["E_MeV"], shift, free.phase_band_deg(ref["E_MeV"]), strict=True):
                    phases.append(dict(**labels, E_MeV=energy, error_deg=error, band_deg=band))
                B, width = binding_energy(free)
                exact = ref["B_MeV"][-1]
                binding.append(dict(**labels, levels=fit["levels"], frequencies=fit["slices"],
                                    phase_rms_deg=np.sqrt(np.mean(shift**2)), B_MeV=B, reference_MeV=exact,
                                    error_eV=1e6*(B-exact), band_eV=1e6*width))
    write_csv(DATA/"phase_shifts.csv", phases)
    write_csv(DATA/"binding_energies.csv", binding)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inputs", "fit", "replay", "collect"])
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with threadpool_limits(1):
        if args.action == "collect":
            collect()
        else:
            for case in ([args.case] if args.case else CASES):
                if args.action == "inputs":
                    inputs(case, args.jobs)
                else:
                    run(case, 151, args.action, args.jobs)

