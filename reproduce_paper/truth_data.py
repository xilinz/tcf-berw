"""Exact references for the figures (package solvers only) -> reproduce_paper/results/truth.json:
  probes[case]  = K and phase (deg) at 10, 20, 30 MeV
  phase_curve[case] = phase (deg) on 1-40 MeV (WS cases)
  K_curve[case] = K on the extraction's own curve grid (cases with a curve file)."""
import csv, glob, json, os, sys
sys.path.insert(0, os.environ.get("TCF_BERW_SRC", "."))
import numpy as np
import tcf_berw as tb
from concurrent.futures import ProcessPoolExecutor
from tcf_berw.core.Constants import hbarc as HB
INTER = {"ws": tb.solvers.WoodsSaxon(), "gauss": tb.solvers.Gaussian(), "pb": tb.solvers.PereyBuck()}
CURVE_CASES = ("ws_Z0_L0", "ws_Z8_L0", "ws_Z8_L2", "pb_Z8_L1", "ws_Z8_L4", "pb_Z0_L0")


def one(case):
    pot, Z, L = case.split("_"); Z, L = int(Z[1:]), int(L[1:]); s = tb.System(L=L, M_R=4.758193725444, Z1Z2=float(Z))
    ph = lambda E, K: np.degrees(tb.delta_from_K(K, np.asarray(E) / HB, L, s.M_R, s.alpha_c)).tolist()
    out = {}; P = np.array([10.0, 20.0, 30.0]); K = tb.solvers.free_K(INTER[pot], s, P); out["probes"] = dict(K=K.tolist(), phase_deg=ph(P, K))
    if pot == "ws":
        E = np.linspace(1.0, 40.0, 79); out["phase_curve"] = dict(E_MeV=E.tolist(), phase_deg=ph(E, tb.solvers.free_K(INTER[pot], s, E)))
    if case in CURVE_CASES:
        rows = list(csv.DictReader(open(f"reproduce_paper/results/calibration_based/{case}_curve.csv"))); E = np.array([float(r["E_MeV"]) for r in rows])
        out["K_curve"] = dict(E_MeV=E.tolist(), K=tb.solvers.free_K(INTER[pot], s, E).tolist())
    return case, out


if __name__ == "__main__":
    cases = sorted({os.path.basename(f)[:-13] for f in glob.glob("reproduce_paper/results/calibration_based/*_L?_summary.json")})
    with ProcessPoolExecutor(6) as ex: res = dict(ex.map(one, cases))
    T = {k: {c: v[k] for c, v in res.items() if k in v} for k in ("probes", "phase_curve", "K_curve")}
    json.dump(T, open("reproduce_paper/results/truth.json", "w"), indent=1); print({k: len(v) for k, v in T.items()})
