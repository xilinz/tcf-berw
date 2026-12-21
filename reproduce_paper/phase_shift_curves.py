"""Phase shifts, signed errors and jackknife bands for Figures 2 and 4.
The saved fits and level tables determine the extracted curves in results/fig13.json.
Only the errors and reference curves require an independent free-space calculation.
"""
import csv, json, os, sys
sys.path.insert(0, os.environ.get("TCF_BERW_SRC", "."))
import numpy as np
import tcf_berw as tb
from concurrent.futures import ProcessPoolExecutor
from tcf_berw.core.Constants import hbarc as HB

INTER = {"ws": tb.solvers.WoodsSaxon(), "pb": tb.solvers.PereyBuck()}
PERFORMANCE_CASE = "ws_Z8_L0"
PHASE_CASES = [f"ws_Z{Z}_L{L}" for Z in (0, 8) for L in range(5)]


def ph(s, E, K):
    return np.degrees(tb.delta_from_K(np.asarray(K), np.asarray(E) / HB, s.L, s.M_R, s.alpha_c))


def wrap(d):
    return (d + 90.0) % 180.0 - 90.0


def one(case):
    pot = case.split("_")[0]; k = tb.load_K(f"reproduce_paper/results/calibration_based/{case}"); s = k.system
    lv = list(csv.DictReader(open(f"reproduce_paper/results/calibration_based/{case}_levels.csv")))
    El = np.array([float(r["E_MeV"]) for r in lv]); wl = np.array([float(r["omega_MeV"]) for r in lv])
    Kraw = np.array([float(r["K_raw"]) for r in lv])
    lo, hi = k.E_range_MeV; Ed = np.linspace(lo, hi, 240)
    Kt = tb.solvers.free_K(INTER[pot], s, Ed); Ke = k(Ed); dK = k.band(Ed)
    pe, pt = ph(s, Ed, Ke), ph(s, Ed, Kt)
    out = dict(E_range_MeV=[lo, hi], E_MeV=Ed.tolist(), K_exact=Kt.tolist(), K_extr=Ke.tolist(), K_band=dK.tolist(),
               K_post_sd=k.post_sd(Ed).tolist(), phase_exact=pt.tolist(), phase_extr=pe.tolist(),
               phase_err=wrap(pe - pt).tolist(), phase_band=k.phase_band_deg(Ed).tolist(),
               levels_E_MeV=El.tolist(), levels_omega_MeV=wl.tolist())
    if case == PERFORMANCE_CASE:
        out["levels_K_raw"] = Kraw.tolist(); out["levels_phase_naive"] = ph(s, El, Kraw).tolist()
    Eu = np.arange(np.ceil(lo), hi, 1.5); out["uniform_E_MeV"] = Eu.tolist(); out["uniform_phase_extr"] = ph(s, Eu, k(Eu)).tolist()
    Ef = np.linspace(0.3, 40.0, 200); out["full_E_MeV"] = Ef.tolist(); out["full_phase_exact"] = ph(s, Ef, tb.solvers.free_K(INTER[pot], s, Ef)).tolist()
    return case, out


if __name__ == "__main__":
    cases = sorted(set(PHASE_CASES) | {PERFORMANCE_CASE})
    with ProcessPoolExecutor(6) as ex: res = dict(ex.map(one, cases))
    json.dump(res, open("reproduce_paper/results/fig13.json", "w"))
    for c, v in res.items():
        e = np.abs(np.array(v["phase_err"])); b = np.array(v["phase_band"])
        print(f"{c}: max |dphase| {e.max():.1e} deg, median band {np.median(b):.1e}, frac within 1 band {np.mean(e <= b):.2f}, 2 bands {np.mean(e <= 2 * b):.2f}")
