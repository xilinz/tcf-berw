"""The p-wave calibration-range footnote: ws Z0 L1 with the separable calibration at R = 0.025, 0.05, 0.1, 0.2 fm
(stored Green's-function calibration data, data/calibration/green) against R = 1 fm.  -> reproduce_paper/results/calibration_range.json (Supplement, footnote of Sec. S2)"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np, tcf_berw as tb


def main():
    s = tb.System(L=1, M_R=4.758193725444); lv = tb.read_levels("data/levels/ws_Z0_L1.csv")
    Kt = tb.solvers.free_K(tb.solvers.WoodsSaxon(), s, np.array([10.0, 20.0, 30.0])); out = {}
    for R, path in [(1.0, "data/calibration/L1_Z0_R1.0.npz")] + [(r, f"data/calibration/green/L1_Z0_R{r}.npz") for r in (0.025, 0.05, 0.1, 0.2)]:
        d = np.load(path)
        cal = tb.calibrate(s, np.unique(d["omega"]), tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"])),
                           data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"]), cal_min_levels="L+3")
        res = tb.fit(lv, s, calibration=cal, method="calibration-based", n_jobs=int(os.environ.get("JOBS", "5")), advice=False)
        e = np.abs(res.K_probe / Kt - 1); out[str(R)] = dict(rel_err=e.tolist(), band=(res.band_probe / np.abs(Kt)).tolist(), J=res.J)
        print(R, "rel err", e, "median", np.median(e), flush=True)
    json.dump(out, open("reproduce_paper/results/calibration_range.json", "w"), indent=1)


if __name__ == "__main__":
    main()
