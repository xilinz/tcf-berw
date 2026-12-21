"""Data for Fig. 3 (the calibration in the current formalism), neutral s wave -> reproduce_paper/results/fig2.json
  qc:    one trap frequency: K_cal(E) and U0 + U_corr on a dense grid; the calibration levels (their crossings)
  ucorr: U_corr = K_cal - U0 at the calibration levels and the per-frequency fits, several trap frequencies
  berw:  U0 + U_corr - U_BERW (the exact trap U function) for the R = 1 fm calibration, at fixed energies against omega."""
import json, os, sys
sys.path.insert(0, os.environ.get("TCF_BERW_SRC", "."))
import numpy as np
import tcf_berw as tb
from tcf_berw.background import U0
from tcf_berw.calibration import free_K_separable
from tcf_berw.core.Constants import hbarc as HB
from tcf_berw.core.poles import exact_U_BERW

L, Z = 0, 0
s = tb.System(L=L, M_R=4.758193725444, Z1Z2=float(Z))


def load(R):
    d = np.load(f"data/calibration/L{L}_Z{Z}_R{R}.npz")
    cal = tb.SeparableCalibration(R=float(d["R"]), lam=float(d["lam"]))
    c = tb.calibrate(s, np.unique(d["omega"]), cal, data=tb.CalibrationData(**{k: d[k] for k in ("E", "omega", "U0", "K_exact")}), cal_min_levels="L+3")
    return d, cal, c


d1, cal1, c1 = load("1.0")
ws = np.array(sorted(c1.slices.sl))
pick = lambda wt: float(ws[np.argmin(np.abs(ws * HB - wt))])
out = {}

# (a) the quantization condition on one trap frequency
w = pick(3.0); m = np.abs(d1["omega"] - w) < 1e-12; Ej = np.sort(d1["E"][m]); Ej = Ej[Ej * HB <= 40]
E = np.linspace(0.3, 40.0, 1200) / HB; ok = c1.covers(E, np.full(E.size, w))
rhs = np.full(E.size, np.nan); rhs[ok] = U0(s, E[ok], w) + c1.U_cal(E[ok], np.full(ok.sum(), w))
out["qc"] = dict(omega_MeV=w * HB, E_MeV=(E * HB).tolist(), K_cal=free_K_separable(s, cal1, E).tolist(), rhs=[float(v) if np.isfinite(v) else None for v in rhs],
                 U_berw=[float(exact_U_BERW(e, w, s.M_R, L)) for e in E], U0=U0(s, E, w).tolist(),
                 levels_E_MeV=(Ej * HB).tolist(), levels_K=free_K_separable(s, cal1, Ej).tolist(),
                 poles_E_MeV=[float(e * HB) for e in tb.background.background(s, w).E_n_list if e * HB < 40])

# (b) U_corr at the levels and the per-frequency fits
rows = []
for wt in (1.0, 2.0, 3.0, 4.5, 6.0):
    w = pick(wt); m = np.abs(d1["omega"] - w) < 1e-12
    Ej = d1["E"][m]; Uj = (d1["K_exact"] - d1["U0"])[m]; o = np.argsort(Ej); Ej, Uj = Ej[o], Uj[o]; keep = Ej * HB <= 40
    Eg = np.linspace(Ej[keep].min(), Ej[keep].max(), 300)
    rows.append(dict(omega_MeV=w * HB, E_MeV=(Ej[keep] * HB).tolist(), U=Uj[keep].tolist(), Eg_MeV=(Eg * HB).tolist(),
                     fit=c1.U_cal(Eg, np.full(Eg.size, w)).tolist()))
out["ucorr"] = rows

# (c) against the exact trap U function (BERW): the difference is the calibration's own contamination
berw = {}
for tag, c in (("1.0", c1),):
    for Et in (5.0, 15.0, 25.0):
        x, y = [], []
        for w in sorted(set(c.slices.sl)):
            e = np.array([Et / HB])
            if not c.covers(e, np.array([w]))[0]: continue
            Eho = (2 * np.arange(80) + L + 1.5) * w
            if np.min(np.abs(e[0] - Eho)) < 0.15 * w: continue
            x.append(w * HB); y.append(float(U0(s, e, w)[0] + c.U_cal(e, np.array([w]))[0] - exact_U_BERW(e[0], w, s.M_R, L)))
        berw[f"R{tag}_E{Et:g}"] = dict(omega_MeV=x, dU=y)
out["berw"] = berw
json.dump(out, open("reproduce_paper/results/fig2.json", "w"), allow_nan=False)
print({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in out.items()}, "qc omega", out["qc"]["omega_MeV"])
for k, v in berw.items():
    x, y = np.array(v["omega_MeV"]), np.abs(np.array(v["dU"]))
    if len(x) > 3:
        sl = np.polyfit(np.log(x[y > 0]), np.log(y[y > 0]), 1)[0]
        print(f"{k}: n {len(x)}, omega {x.min():.2f}-{x.max():.2f} MeV, |dU| {y.min():.1e}..{y.max():.1e}, log-log slope {sl:.2f}")
