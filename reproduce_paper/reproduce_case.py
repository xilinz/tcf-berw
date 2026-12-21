"""Reproduce one benchmark from the spectra and calibration data in data/.
args: pot(ws|gauss|pb) Z L [R_cal]  ->  reproduce_paper/results/calibration_based/{pot}_Z{Z}_L{L}[_Rc{R}]_{K.json,summary.json,curve.csv,levels.csv}"""
import os, sys
sys.path.insert(0, os.environ.get("TCF_BERW_SRC", "."))
import numpy as np
import tcf_berw as tb


# The workflow runs under main(): fits with n_jobs > 1 start worker processes, which re-import this file on
# platforms and Python versions that do not fork (e.g. Python >= 3.14 on Linux, macOS, Windows).
def main():
    pot, Z, L = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); RC = sys.argv[4] if len(sys.argv) > 4 else "1.0"
    M_R = 4.758193725444                        # reduced mass mu c^2 = 938.92 MeV, in fm^-1
    system = tb.System(L=L, M_R=M_R, Z1Z2=float(Z))
    d = np.load(f"data/calibration/L{L}_Z{Z}_R{RC}.npz")
    calib = tb.calibrate(system, np.unique(d["omega"]), tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"])),
                         data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"]), cal_degree="paper")
    res = tb.fit(tb.read_levels(f"data/levels/{pot}_Z{Z}_L{L}.csv"), system, calibration=calib, method="calibration-based", n_jobs=int(os.environ.get("JOBS", "5")))
    name = f"{pot}_Z{Z}_L{L}" + ("" if RC == "1.0" else f"_Rc{RC}")
    folder = "reproduce_paper/results/calibration_based"
    os.makedirs(folder, exist_ok=True)
    tb.save_result(res, f"{folder}/{name}")
    print(name, "J", res.J, "K", res.K_probe, "band", res.band_probe)


if __name__ == "__main__":
    main()
