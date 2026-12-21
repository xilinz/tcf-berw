"""The calibration-free method for neutral systems (fit(..., method='calibration-free'), the default) on the 15 neutral
cases of the paper, compared with the calibration-based method of the paper (reproduce_paper/results/calibration_based) and the exact K.

    python reproduce_paper/berw_route.py [pot L ...]     ->  reproduce_paper/results/calibration_free/{pot}_Z0_L{L}_summary.json, reproduce_paper/results/berw_route.json

Use --refresh-comparison to update the paired calibrated results without repeating the neutral fits.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.environ.get("TCF_BERW_SRC", "."))
import numpy as np
import tcf_berw as tb

M_R = 4.758193725444                        # reduced mass mu c^2 = 938.92 MeV, in fm^-1
EXACT = dict(ws=tb.solvers.WoodsSaxon(), gauss=tb.solvers.Gaussian(), pb=tb.solvers.PereyBuck())
OUT = "reproduce_paper/results/calibration_free"


# The workflow runs under main(): fits with n_jobs > 1 start worker processes, which re-import this file on
# platforms and Python versions that do not fork (e.g. Python >= 3.14 on Linux, macOS, Windows).
def comparison(summary, reference):
    if summary["probes_MeV"] != [10., 20., 30.]:
        raise ValueError("The comparison requires probes at 10, 20 and 30 MeV.")
    delta = np.abs(np.asarray(summary["K"]) - reference)
    return dict(n_levels=summary["hyper"]["n_levels"],
                rel_err=(delta / np.abs(reference)).tolist(),
                err_over_band=(delta / np.asarray(summary["band"])).tolist())


def main():
    os.makedirs(OUT, exist_ok=True)

    cases = [(p, int(L)) for p, L in zip(sys.argv[1::2], sys.argv[2::2])] or [(p, L) for p in EXACT for L in range(5)]
    table = json.load(open("reproduce_paper/results/berw_route.json")) if os.path.exists("reproduce_paper/results/berw_route.json") else {}
    if sys.argv[1:] == ["--refresh-comparison"]:
        if not table:
            raise FileNotFoundError("Generate berw_route.json before refreshing comparisons.")
        with open("reproduce_paper/results/truth.json") as stream:
            probes = json.load(stream)["probes"]
        for name, entry in table.items():
            with open(f"reproduce_paper/results/calibration_based/{name}_summary.json") as stream:
                summary = json.load(stream)
            entry["calibration_route"] = comparison(summary, np.asarray(probes[name]["K"]))
        with open("reproduce_paper/results/berw_route.json", "w") as stream:
            json.dump(table, stream, indent=1)
        return
    for pot, L in cases:
        name = f"{pot}_Z0_L{L}"
        system = tb.System(L=L, M_R=M_R)
        levels = tb.read_levels(f"data/levels/{name}.csv")
        t0 = time.time()
        res = tb.fit(levels, system, method="calibration-free", n_jobs=int(os.environ.get("JOBS", "5")), advice=False)
        minutes = (time.time() - t0) / 60
        tb.save_result(res, f"{OUT}/{name}")
        K = np.asarray(tb.solvers.free_K(EXACT[pot], system, res.probes_MeV), float)
        b = res.benchmark(K)
        ref = json.load(open(f"reproduce_paper/results/calibration_based/{name}_summary.json"))
        paired = comparison(ref, K)
        table[name] = dict(n_levels=res.hyper["n_levels"], n_slices=res.hyper["n_slices"],
                           E_min_MeV=float(np.min(res.levels["E_MeV"])), J=res.J, minutes=round(minutes, 2),
                           rel_err=b["rel_err"].tolist(), err_over_band=b["err_over_band"].tolist(),
                           phase_err_deg=b["phase_err_deg"].tolist(),
                           calibration_route=paired)
        json.dump(table, open("reproduce_paper/results/berw_route.json", "w"), indent=1)
        print(f"{name}: {res.hyper['n_levels']} levels, J {res.J:g}, {minutes:.1f} min; rel err "
              f"{np.array2string(b['rel_err'], precision=1)}, err/band {np.array2string(b['err_over_band'], precision=2)}; "
              f"calibration route {np.array2string(np.asarray(paired['rel_err']), precision=1)}", flush=True)


if __name__ == "__main__":
    main()
