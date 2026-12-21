"""A charged (Z1Z2 = 8) Perey-Buck nonlocal P wave from the shipped level table, with the shipped calibration levels
(generating a charged calibration takes minutes per trap frequency for the background poles, which are then cached)."""
import numpy as np
import tcf_berw as tb


# The workflow runs under main(): fits with n_jobs > 1 start worker processes, which re-import this file on
# platforms and Python versions that do not fork (e.g. Python >= 3.14 on Linux, macOS, Windows).
def main():
    system = tb.System(L=1, M_R=4.758193725444, Z1Z2=8)            # M_R in fm^-1: reduced mass mu c^2 = 938.92 MeV
    d = np.load("data/calibration/L1_Z8_R1.0.npz")
    calib = tb.calibrate(system, np.unique(d["omega"]), data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"]))
    res = tb.fit(tb.read_levels("data/levels/pb_Z8_L1.csv"), system, calibration=calib, n_jobs=5)
    b = res.benchmark(tb.solvers.free_K(tb.solvers.PereyBuck(), system, res.probes_MeV))
    print("phase shift (deg):", res.phase_deg(res.probes_MeV, res.K_probe))
    print("relative error:", b["rel_err"], "error/band:", b["err_over_band"])


if __name__ == "__main__":
    main()
