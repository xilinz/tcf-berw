"""What a level-by-level BERW analysis (trap contamination ignored) gets wrong, against the extraction.
For each Woods-Saxon case: the phase shift each trapped level gives when its raw K is taken as the free-space K,
compared with the exact phase shift at that energy -> reproduce_paper/results/naive_berw.json."""
import csv, json, os, sys
sys.path.insert(0, os.environ.get("TCF_BERW_SRC", "."))
import numpy as np
import tcf_berw as tb
from concurrent.futures import ProcessPoolExecutor
from tcf_berw.core.Constants import hbarc as HB


def wrap(d):
    return (d + 90.0) % 180.0 - 90.0


def one(case):
    k = tb.load_K(f"reproduce_paper/results/calibration_based/{case}"); s = k.system
    lv = list(csv.DictReader(open(f"reproduce_paper/results/calibration_based/{case}_levels.csv")))
    E = np.array([float(r["E_MeV"]) for r in lv]); w = np.array([float(r["omega_MeV"]) for r in lv])
    Kraw = np.array([float(r["K_raw"]) for r in lv]); Kt = tb.solvers.free_K(tb.solvers.WoodsSaxon(), s, E)
    ph = lambda K: np.degrees(tb.delta_from_K(K, E / HB, s.L, s.M_R, s.alpha_c))
    d_naive = np.abs(wrap(ph(Kraw) - ph(Kt))); d_extr = np.abs(wrap(ph(k(E)) - ph(Kt)))
    wmin = w.min(); lo = np.abs(w - wmin) < 1e-9
    return case, dict(n=int(E.size), omega_min=float(wmin), omega_max=float(w.max()),
                      naive_median=float(np.median(d_naive)), naive_max=float(d_naive.max()),
                      naive_lowest_omega_max=float(d_naive[lo].max()), naive_lowest_omega_median=float(np.median(d_naive[lo])),
                      rel_K_naive_median=float(np.median(np.abs(Kraw / Kt - 1))),
                      extr_median=float(np.median(d_extr)), extr_max=float(d_extr.max()))


if __name__ == "__main__":
    cases = [f"ws_Z{Z}_L{L}" for Z in (0, 8) for L in range(5)]
    with ProcessPoolExecutor(6) as ex: res = dict(ex.map(one, cases))
    json.dump(res, open("reproduce_paper/results/naive_berw.json", "w"), indent=1)
    for c, v in res.items():
        print(f"{c}: naive |dphase| median {v['naive_median']:.2e} max {v['naive_max']:.2e} deg; lowest omega ({v['omega_min']:.2f} MeV) "
              f"median {v['naive_lowest_omega_median']:.2e} max {v['naive_lowest_omega_max']:.2e}; extraction median {v['extr_median']:.1e} max {v['extr_max']:.1e}")
