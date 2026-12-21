"""Truncation of the pole sum U0 at N = 151 poles (Supplemental Material, Sec. S1), for neutral systems, where the
poles and residues are known in closed form.

1. The tail left out, U0(N = infinity) - U0(N = 151), relative to the full BERW function on the energy window, for
   omega = 1, 3, 6.9 MeV and l = 0-4, and its fall-off with N (the sum to 40000 poles stands for N = infinity).
2. The extracted K with N = 151 and N = 301 poles, calibration and application with the same N (neutral Woods-Saxon,
   l = 0, 2, 3, 4; a few minutes per fit with 5 processes).

    python reproduce_paper/pole_truncation.py            ->  reproduce_paper/results/pole_truncation.json
    python reproduce_paper/pole_truncation.py --no-refit     (part 1 only, seconds)
"""
import json
import os
import sys

import numpy as np
from scipy.special import gammaln

import tcf_berw as tb
import tcf_berw.background as B
from tcf_berw.core.poles import exact_U_BERW

HB = 197.3269804
M_R = 4.758193725444                        # reduced mass mu c^2 = 938.92 MeV, in fm^-1
OUT = "reproduce_paper/results/pole_truncation.json"


def ho_poles(L, w, n_max):
    """Oscillator levels E_n = (2n + L + 3/2) w and residues R_n (fm^-1 units), n = 0..n_max, in log form."""
    b = 1 / np.sqrt(M_R * w)
    n = np.arange(n_max + 1)
    dfac = np.prod(np.arange(2 * L + 1, 0, -2)) if L > 0 else 1.0
    ln_R = (np.log(2) + gammaln(n + 1) - (2 * L + 3) * np.log(b) - gammaln(n + L + 1.5)
            + 2 * (gammaln(n + L + 1.5) - gammaln(n + 1) - gammaln(L + 1.5)))
    return (2 * n + L + 1.5) * w, np.exp(ln_R) * dfac ** 2 / (2 * M_R)


def pole_sum(E, Ei, Ri, L):
    return -np.sum(Ri[None, :] / (E[:, None] - Ei[None, :]) * (E[:, None] / Ei[None, :]) ** (L + 2), axis=1)


def tail_table():
    rows = []
    for hw in (1.0, 3.0, 6.9):
        w = hw / HB
        for L in range(5):
            Ei, Ri = ho_poles(L, w, 40000)
            E = np.linspace(0.5, 40.0, 800) / HB
            E = E[np.min(np.abs(E[:, None] - Ei[None, :200]), axis=1) > 0.02 * w]      # not on a pole
            full = pole_sum(E, Ei, Ri, L)
            tail = {N: full - pole_sum(E, Ei[:N], Ri[:N], L) for N in (151, 301, 601, 1201)}
            rel = np.abs(tail[151] / exact_U_BERW(E, w, M_R, L))
            top = np.array([40.0]) / HB
            t40 = [float(abs(pole_sum(top, Ei, Ri, L) - pole_sum(top, Ei[:N], Ri[:N], L))[0]) for N in (151, 301, 601, 1201)]
            rows.append(dict(hw_MeV=hw, L=L, E_151_MeV=float(Ei[150] * HB), median_rel_tail=float(np.median(rel)),
                             tail_40MeV_fm=t40[0],
                             falloff_exponent=[float(np.log2(t40[k] / t40[k + 1])) for k in range(3)]))
    return rows


def refit(L, n_max):
    system = tb.System(L=L, M_R=M_R, pole_count=n_max + 1)
    d = np.load(f"data/calibration/L{L}_Z0_R1.0.npz")
    U0 = np.empty_like(d["E"])
    for w in np.unique(d["omega"]):
        m = d["omega"] == w
        U0[m] = B.U0(system, d["E"][m], w)
    calib = tb.calibrate(system, np.unique(d["omega"]), tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"])),
                         data=tb.CalibrationData(E=d["E"], omega=d["omega"], U0=U0, K_exact=d["K_exact"]), cal_min_levels="L+3")
    res = tb.fit(tb.read_levels(f"data/levels/ws_Z0_L{L}.csv"), system, calibration=calib, method="calibration-based",
                 n_jobs=int(os.environ.get("JOBS", "5")), advice=False)
    return res, float(np.max(np.abs(U0 - d["U0"]) / np.abs(d["U0"])))


def main():
    out = dict(tail=tail_table())
    for r in out["tail"]:
        print(f"hw {r['hw_MeV']:4.1f} L {r['L']}: median |tail/U| {r['median_rel_tail']:.1e}, tail at 40 MeV "
              f"{r['tail_40MeV_fm']:.2e} fm^-(2L+1), fall-off exponents {np.round(r['falloff_exponent'], 2)}", flush=True)
    if "--no-refit" not in sys.argv:
        out["refit"] = []
        for L in (0, 2, 3, 4):
            system = tb.System(L=L, M_R=M_R)
            K_ex = np.asarray(tb.solvers.free_K(tb.solvers.WoodsSaxon(), system, [10.0, 20.0, 30.0]))
            fits = {}
            for n_max in (150, 300):
                res, dU = refit(L, n_max)
                fits[n_max + 1] = dict(J=res.J, K=np.asarray(res.K_probe).tolist(), band=np.asarray(res.band_probe).tolist(),
                                       max_rel_change_U0=dU,
                                       rel_err=(np.abs(np.asarray(res.K_probe) - K_ex) / np.abs(K_ex)).tolist())
            dK = np.abs(np.asarray(fits[301]["K"]) - np.asarray(fits[151]["K"])) / np.abs(K_ex)
            out["refit"].append(dict(L=L, E_MeV=[10.0, 20.0, 30.0], N151=fits[151], N301=fits[301], rel_dK=dK.tolist()))
            print(f"L {L}: U0 changes by up to {fits[301]['max_rel_change_U0']:.1e}; |K301 - K151|/|K| "
                  f"{np.array2string(dK, precision=1)}; rel err {np.array2string(np.asarray(fits[151]['rel_err']), precision=1)} "
                  f"(151) {np.array2string(np.asarray(fits[301]['rel_err']), precision=1)} (301)", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
