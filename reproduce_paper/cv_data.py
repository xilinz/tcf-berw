"""The cross-validated choice and the jackknife replicates of one full fit (Supplemental Material, Sec. S3 and
Fig. S1): the charged Woods-Saxon s wave of Fig. 2 of the main text, with the paper's R = 1 fm calibration.  The
cross-validation profiles (lowest loss at each value of J, log10 A/A_seed, r, rho), the choice, K of every
delete-one-trap-frequency replicate at 10, 20, 30 MeV, the estimate, its band and the exact K.

    python reproduce_paper/cv_data.py      ->  reproduce_paper/results/cv_ws_Z8_L0.json
"""
import json
import os

import numpy as np

import tcf_berw as tb

M_R = 4.758193725444                        # reduced mass mu c^2 = 938.92 MeV, in fm^-1
OUT = "reproduce_paper/results/cv_ws_Z8_L0.json"


def main():
    L, Z = 0, 8
    system = tb.System(L=L, M_R=M_R, Z1Z2=float(Z))
    d = np.load(f"data/calibration/L{L}_Z{Z}_R1.0.npz")
    calib = tb.calibrate(system, np.unique(d["omega"]), tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"])),
                         data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"]), cal_min_levels="L+3")
    res = tb.fit(tb.read_levels(f"data/levels/ws_Z{Z}_L{L}.csv"), system, calibration=calib, method="calibration-based",
                 n_jobs=int(os.environ.get("JOBS", "5")), advice=False)
    t = tb.cv_table(res)
    K_ex = np.asarray(tb.solvers.free_K(tb.solvers.WoodsSaxon(), system, res.probes_MeV), float)
    out = dict(case=f"ws_Z{Z}_L{L}", probes_MeV=np.asarray(res.probes_MeV).tolist(),
               profiles={k: [np.asarray(x).tolist(), np.asarray(y).tolist()] for k, (x, y) in t["profiles"].items()},
               choice={k: v for k, v in t["choice"].items()}, n_evals=t["n_evals"], n_reselected=t["n_reselected"],
               K_replicates=[r["K"] for r in t["replicates"]], K=np.asarray(res.K_probe).tolist(),
               band=np.asarray(res.band_probe).tolist(), K_exact=K_ex.tolist(), n_levels=res.hyper["n_levels"],
               n_slices=res.hyper["n_slices"])
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    print(f"{out['case']}: choice {t['choice']}, {t['n_evals']} evaluations, {t['n_reselected']} replicates re-chosen; "
          f"rel err {np.abs(np.asarray(res.K_probe) - K_ex) / np.abs(K_ex)}, rel band {np.asarray(res.band_probe) / np.abs(K_ex)}",
          flush=True)


if __name__ == "__main__":
    main()
