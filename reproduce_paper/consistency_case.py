"""Self-consistency test (synthetic data with a known answer) with the package alone.  args: pot Z L draw
-> reproduce_paper/results/consistency/{pot}_Z{Z}_L{L}_d{draw}.json.
The fit problem of the real case is assembled by tb.extract.prepare (levels, calibration nuisance G, floor D0, terms
F); the full fit is made on the real data, at its cross-validated choice (J, A, r, rho); then
    R_syn = K_exact(E)/s + sum_{b>=1} beta_ab T_a q^b + G xi + sqrt(D0) eps,  beta_ab = c_ab g_ab,  g_ab ~ N(0, 1),
with c_ab the fitted contamination coefficients of the real data (no white term): a contamination of the size of
the real one, term by term, with random signs and sizes.  (The regularization widths sigma_ab are not used to draw
it: the cross-validation leaves the low orders nearly unregularized, so sigma_ab of those terms is not a size.)
The full extraction (cross-validation, fit and jackknife with local reselection) is rerun on R_syn."""
import os, sys, json, time
sys.path.insert(0, os.environ.get("TCF_BERW_SRC", "."))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import tcf_berw as tb
from tcf_berw import extract as X
from tcf_berw.protocol import fit as PF
from tcf_berw.core.Constants import hbarc as HB


# The workflow runs under main(): fits with n_jobs > 1 start worker processes, which re-import this file on
# platforms and Python versions that do not fork (e.g. Python >= 3.14 on Linux, macOS, Windows).
def main():
    pot, Z, L, draw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    out_path = f"reproduce_paper/results/consistency/{pot}_Z{Z}_L{L}_d{draw}.json"
    JOBS = int(os.environ.get("JOBS", "5"))
    system = tb.System(L=L, M_R=4.758193725444, Z1Z2=float(Z))
    d = np.load(f"data/calibration/L{L}_Z{Z}_R1.0.npz")
    calib = tb.calibrate(system, np.unique(d["omega"]), tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"])),
                         data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"]), cal_min_levels="L+3")
    p = X.prepare(tb.read_levels(f"data/levels/{pot}_Z{Z}_L{L}.csv"), system, calibration=calib, method="calibration-based")
    G, D0, F, R, om, terms, g, E = p.G, p.D0, p.F, p.R, p.omega, p.terms, p.g, p.E
    grid = PF.Grid(); t0 = time.time()
    real = (G, D0, F, R, om, terms, grid)
    with ProcessPoolExecutor(JOBS, initializer=PF._init_worker, initargs=(real,)) as ex:
        ctx = PF.Context(*real); k_real = PF.search(ctx, ex.map)
    c_real = ctx.fit(k_real)[0]
    inter = {"ws": tb.solvers.WoodsSaxon(), "gauss": tb.solvers.Gaussian(), "pb": tb.solvers.PereyBuck()}[pot]
    Kx = tb.solvers.free_K(inter, system, E * HB); Kp = tb.solvers.free_K(inter, system, np.asarray(X.PROBES_MeV))
    rng = np.random.default_rng(1000003 * draw + 1009 * L + 101 * Z + {"ws": 1, "gauss": 2, "pb": 3}[pot])
    b1 = np.array([t[1] >= 1 for t in terms])
    beta = c_real[b1] * rng.normal(0.0, 1.0, int(b1.sum())); trap = F[:, b1] @ beta
    calerr = G @ rng.normal(0.0, 1.0, G.shape[1]) + np.sqrt(D0) * rng.normal(0.0, 1.0, len(D0))
    Rs = Kx / system.scale + trap + calerr
    syn = (G, D0, F, Rs, om, terms, grid)
    with ProcessPoolExecutor(JOBS, initializer=PF._init_worker, initargs=(syn,)) as ex:
        sel = PF.select_and_jackknife(*syn, mapper=ex.map)
    K = (g @ sel.c) * system.scale; Kj = (sel.rep_c @ g.T) * system.scale; n = len(Kj)
    band = np.sqrt((n - 1) / n * np.sum((Kj - Kj.mean(0)) ** 2, 0))
    out = dict(pot=pot, Z=Z, L=L, draw=draw, J_real=grid.J[k_real[0]], key_real=list(k_real), J=sel.J,
               key=list(sel.key), K_true=Kp.tolist(), K=K.tolist(), band=band.tolist(),
               n_reselected=sel.n_reselected, trap_over_R=float(np.median(np.abs(trap) / np.abs(Rs))),
               real_trap_over_R=float(np.median(np.abs(R - Kx / system.scale) / np.abs(R))), sec=time.time() - t0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True); json.dump(out, open(out_path, "w"), indent=1)
    z = np.abs(K - Kp) / band
    print(f"{pot} Z{Z} L{L} d{draw}: real key {k_real} syn key {sel.key} rel err {np.array2string(np.abs(K / Kp - 1), precision=2)} "
          f"err/band {np.array2string(z, precision=2)} ({out['sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
