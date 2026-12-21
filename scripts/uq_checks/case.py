"""Checks of the uncertainty (docs/UQ_CHECKS.md).  Run from the repository root.  args: pot Z L mode
  default : the default grid (local-reselection jackknife)
  wide    : every grid axis extended by one or two values at each end (J also 1e-8)
  jackfull: the default grid, but every jackknife replicate re-chooses (J, A, r, rho) over the whole grid
-> uq_checks_out/{pot}_Z{Z}_L{L}_{mode}.json"""
import itertools, json, os, sys, time
sys.path.insert(0, ".")
import numpy as np
import tcf_berw as tb
import tcf_berw.protocol.fit as PF


class FullGrid(PF.Grid):
    def neighbours(self, k):                      # used only by the jackknife replicates
        return list(itertools.product(*(range(n) for n in self.dims)))


WIDE = PF.Grid(J=PF.J_GRID + (1e-8,), lA=(-8,) + PF.LA_STEPS + (24,), r=(0.002,) + PF.R_GRID + (1.0,),
               rho=(3e-5,) + PF.RHO_GRID + (3.0,))


def main():
    pot, Z, L, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    INTER = {"ws": tb.solvers.WoodsSaxon(), "gauss": tb.solvers.Gaussian(), "pb": tb.solvers.PereyBuck()}
    system = tb.System(L=L, M_R=4.758193725444, Z1Z2=float(Z))
    d = np.load(f"data/calibration/L{L}_Z{Z}_R1.0.npz")
    calib = tb.calibrate(system, np.unique(d["omega"]), tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"])),
                         data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=d["U0"], K_exact=d["K_exact"]), cal_degree="auto", cal_min_levels="L+3")
    grid = {"default": None, "wide": WIDE, "jackfull": FullGrid()}[mode]
    t0 = time.time()
    res = tb.fit(tb.read_levels(f"data/levels/{pot}_Z{Z}_L{L}.csv"), system, calibration=calib, method="calibration-based",
                 grid=grid, n_jobs=int(os.environ.get("JOBS", "5")), advice=False)
    P = np.array([10.0, 20.0, 30.0]); Kt = np.asarray(tb.solvers.free_K(INTER[pot], system, P), float)
    s = res.selection; h = res.hyper
    out = dict(case=f"{pot}_Z{Z}_L{L}", mode=mode, seconds=time.time() - t0, n_slices=h["n_slices"],
               key=list(map(int, s.key)), J=s.J, A_step=s.A_step, r=s.r, rho=s.rho, on_edge=s.on_edge,
               rep_keys=[list(map(int, k)) for k in s.rep_keys], n_reselected=s.n_reselected,
               K=list(map(float, res.K_probe)), band=list(map(float, res.band_probe)), K_true=Kt.tolist(),
               rel_err=list(np.abs(np.asarray(res.K_probe) / Kt - 1)),
               err_over_band=list(np.abs(np.asarray(res.K_probe) - Kt) / np.asarray(res.band_probe)))
    os.makedirs("uq_checks_out", exist_ok=True)
    json.dump(out, open(f"uq_checks_out/{pot}_Z{Z}_L{L}_{mode}.json", "w"), indent=1, default=float)
    print(out["case"], mode, "key", out["key"], "relerr", ["%.1e" % x for x in out["rel_err"]],
          "err/band", ["%.2f" % x for x in out["err_over_band"]], "%.0fs" % out["seconds"], flush=True)


if __name__ == "__main__":
    main()
