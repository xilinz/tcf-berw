"""Extended calibration window study.  args: pot Z L tag n_min(or none) wlo whi
Fits data/levels/{pot}_Z{Z}_L{L}.csv restricted to wlo <= hbar omega <= whi with the exported R = 1 fm calibration,
cal_levels_min = n_min; the rule of the paper (L + 3 calibration levels per trap frequency) except for tags
starting with "default" or "newrule" (one level for these study cases); scores against the exact K.  -> calwin_out/{case}_{tag}.json"""
import json, os, sys, time
sys.path.insert(0, ".")
import numpy as np
import tcf_berw as tb
from tcf_berw.core.Constants import hbarc as HB


# The workflow runs under main(): fits with n_jobs > 1 start worker processes, which re-import this file on
# platforms and Python versions that do not fork (e.g. Python >= 3.14 on Linux, macOS, Windows).
def main():
    pot, Z, L, tag, nmin, wlo, whi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], float(sys.argv[6]), float(sys.argv[7])
    nmin = None if nmin == "none" else int(nmin)
    INTER = {"ws": tb.solvers.WoodsSaxon(), "gauss": tb.solvers.Gaussian(), "pb": tb.solvers.PereyBuck()}
    system = tb.System(L=L, M_R=4.758193725444, Z1Z2=float(Z))
    d = np.load(f"data/calibration/L{L}_Z{Z}_R1.0.npz")
    calib = tb.calibrate(system, np.unique(d["omega"]), tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"])),
                         data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"]),
                         cal_levels_min=nmin, cal_degree="auto", cal_min_levels=1 if tag.startswith(("default", "newrule")) else "L+3")
    lv = tb.read_levels(f"data/levels/{pot}_Z{Z}_L{L}.csv")
    m = (np.asarray(lv["omega_MeV"]) >= wlo - 1e-6) & (np.asarray(lv["omega_MeV"]) <= whi + 1e-6)
    lv = {k: np.asarray(v)[m] for k, v in lv.items()}
    t0 = time.time()
    res = tb.fit(lv, system, calibration=calib, method="calibration-based", n_jobs=int(os.environ.get("JOBS", "5")), advice=False)
    P = np.array([10.0, 20.0, 30.0]); Kt = tb.solvers.free_K(INTER[pot], system, P)
    c = res.curve; Ec = np.asarray(c["E_MeV"], float); Kc = np.asarray(c["K_free"], float); bc = np.asarray(c["band"], float)
    Ktc = tb.solvers.free_K(INTER[pot], system, Ec)
    used = np.unique(np.round(res.problem.omega * HB, 4)) if hasattr(res, "problem") else None
    out = dict(case=f"{pot}_Z{Z}_L{L}", tag=tag, n_min=nmin, wlo=wlo, whi=whi, J=res.J, seconds=time.time() - t0,
               K_probe=list(map(float, res.K_probe)), band_probe=list(map(float, res.band_probe)), K_true=Kt.tolist(),
               relerr_probe=(np.abs(np.asarray(res.K_probe) - Kt) / np.abs(Kt)).tolist(),
               band_over_err=(np.asarray(res.band_probe) / np.abs(np.asarray(res.K_probe) - Kt)).tolist(),
               curve_E=Ec.tolist(), curve_relerr=(np.abs(Kc - Ktc) / np.abs(Ktc)).tolist(), curve_relband=(bc / np.abs(Ktc)).tolist(),
               hyper={k: v for k, v in res.hyper.items() if k in ("n_levels", "n_slices", "floor", "ell_MeV", "kappa", "alerts", "t_range")},
               cal_dropped=list(calib.dropped_MeV), cal_Etop={f"{w*HB:.4f}": t * HB for w, t in calib.fits.E_top.items() if t * HB > 40.0001})
    os.makedirs("calwin_out", exist_ok=True)
    json.dump(out, open(f"calwin_out/{out['case']}_{tag}.json", "w"), indent=1, default=float)
    print(out["case"], tag, "slices", out["hyper"]["n_slices"], "levels", out["hyper"]["n_levels"], "relerr", ["%.1e" % x for x in out["relerr_probe"]],
          "band/err", ["%.2f" % x for x in out["band_over_err"]], "%.0fs" % out["seconds"])


if __name__ == "__main__":
    main()
