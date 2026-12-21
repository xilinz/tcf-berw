"""Ideal zero-range calibration (the R -> 0 limit): U0 + U_corr = exact BERW U, sampled at `npt` energies inside every
pole interval of the free trap (and below the first pole), up to one interval above E_cap -- no level-count limit.
Neutral WS only.  args: L tag wlo whi npt  -> calwin_out/ws_Z0_L{L}_{tag}.json"""
import json, os, sys, time
sys.path.insert(0, ".")
import numpy as np
import tcf_berw as tb
from tcf_berw.core.Constants import hbarc as HB
from tcf_berw.core.poles import exact_U_BERW
from tcf_berw.background import U0
from tcf_berw.calibration import merge_omegas


# The workflow runs under main(): fits with n_jobs > 1 start worker processes, which re-import this file on
# platforms and Python versions that do not fork (e.g. Python >= 3.14 on Linux, macOS, Windows).
def main():
    L, tag, wlo, whi, npt = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    system = tb.System(L=L, M_R=4.758193725444, Z1Z2=0.0)
    lv = tb.read_levels(f"data/levels/ws_Z0_L{L}.csv")
    m = (np.asarray(lv["omega_MeV"]) >= wlo - 1e-6) & (np.asarray(lv["omega_MeV"]) <= whi + 1e-6)
    lv = {k: np.asarray(v)[m] for k, v in lv.items()}
    oms = np.unique(merge_omegas(np.asarray(lv["omega_MeV"], float)) / HB)
    fr = (np.arange(npt) + 0.5) / npt
    E_all, w_all = [], []
    for w in oms:
        poles = (2 * np.arange(0, 400) + L + 1.5) * w
        edges = np.concatenate([[0.0], poles]); top = np.searchsorted(poles, system.E_cap_MeV / HB) + 1
        for i in range(top + 1):
            a, b = edges[i], edges[i + 1]; E_all += list(a + fr * (b - a)); w_all += [w] * npt
    E_all, w_all = np.array(E_all), np.array(w_all)
    u0 = np.concatenate([U0(system, E_all[w_all == w], w) for w in oms])
    order = np.concatenate([np.where(w_all == w)[0] for w in oms]); U0a = np.empty_like(u0); U0a[order] = u0
    KX = np.array([exact_U_BERW(e, w, system.M_R, L) for e, w in zip(E_all, w_all)])
    calib = tb.calibrate(system, oms, tb.SeparableCalibration(R=1.0, lam=1.0),
                         data=tb.CalibrationData(E=E_all, omega=w_all, U0=U0a, K_exact=KX), cal_degree="auto", cal_min_levels="L+3")
    t0 = time.time()
    res = tb.fit(lv, system, calibration=calib, method="calibration-based", n_jobs=int(os.environ.get("JOBS", "4")), advice=False)
    W = tb.solvers.WoodsSaxon(); P = np.array([10.0, 20.0, 30.0]); Kt = tb.solvers.free_K(W, system, P)
    c = res.curve; Ec = np.asarray(c["E_MeV"], float); Kc = np.asarray(c["K_free"], float); bc = np.asarray(c["band"], float)
    Ktc = tb.solvers.free_K(W, system, Ec)
    out = dict(case=f"ws_Z0_L{L}", tag=tag, wlo=wlo, whi=whi, npt=npt, J=res.J, seconds=time.time() - t0,
               K_probe=list(map(float, res.K_probe)), band_probe=list(map(float, res.band_probe)), K_true=Kt.tolist(),
               relerr_probe=(np.abs(np.asarray(res.K_probe) - Kt) / np.abs(Kt)).tolist(),
               band_over_err=(np.asarray(res.band_probe) / np.abs(np.asarray(res.K_probe) - Kt)).tolist(),
               curve_E=Ec.tolist(), curve_relerr=(np.abs(Kc - Ktc) / np.abs(Ktc)).tolist(), curve_relband=(bc / np.abs(Ktc)).tolist(),
               hyper={k: v for k, v in res.hyper.items() if k in ("n_levels", "n_slices", "floor", "ell_MeV", "kappa", "alerts", "t_range")})
    os.makedirs("calwin_out", exist_ok=True)
    json.dump(out, open(f"calwin_out/{out['case']}_{tag}.json", "w"), indent=1, default=float)
    print(out["case"], tag, "slices", out["hyper"]["n_slices"], "levels", out["hyper"]["n_levels"], "relerr", ["%.1e" % x for x in out["relerr_probe"]],
          "band/err", ["%.2f" % x for x in out["band_over_err"]], "%.0fs" % out["seconds"])


if __name__ == "__main__":
    main()
