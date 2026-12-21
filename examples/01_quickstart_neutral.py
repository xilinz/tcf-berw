"""Quickstart: a neutral Woods-Saxon S wave from scratch (a few minutes on 5 cores).
The trapped levels are generated here with tcf_berw.solvers; in practice they come from your many-body calculation
as a table of (omega_MeV, E_MeV).  For a neutral system fit() uses the calibration-free method (the exact BERW function);
method="calibration-based" runs the calibration-based method that charged systems use."""
import numpy as np
from threadpoolctl import threadpool_limits
import tcf_berw as tb


# The workflow runs under main(): fits with n_jobs > 1 start worker processes, which re-import this file on
# platforms and Python versions that do not fork (e.g. Python >= 3.14 on Linux, macOS, Windows).
def main():
    system = tb.System.from_mass(L=0, mass_MeV=469.45)                       # reduced mass of two nucleon-mass clusters
    ws = tb.solvers.WoodsSaxon(V0=60.0, R=1.5, a=0.5)
    # Keep the eigensolver reproducible when the host uses multithreaded BLAS.
    with threadpool_limits(limits=1, user_api="blas"):
        levels = tb.solvers.level_table(ws, system, omegas_MeV=np.linspace(1.0, 5.0, 25))
    tb.write_levels("levels_ws_L0.csv", levels)                               # the data table the package takes

    res = tb.fit(tb.read_levels("levels_ws_L0.csv"), system, n_jobs=5)
    K_true = tb.solvers.free_K(ws, system, res.probes_MeV)
    print("Method:", res.hyper["method"], "| J =", res.J, "| alerts:", res.hyper["alerts"])
    for E, K, b, e, z, dph in zip(res.probes_MeV, res.K_probe, res.band_probe, *res.benchmark(K_true).values()):
        print(f"E = {E:4.1f} MeV  K = {K:+.10f} +- {b:.1e} fm^-1   rel. error {e:.1e}  error/band {z:.2f}  phase error {dph:.1e} deg")
    tb.save_result(res, "ws_L0")                                              # summary JSON, K(E) curve, per-level fit


if __name__ == "__main__":
    main()
