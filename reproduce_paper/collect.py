"""Score every reproduce_paper/results/calibration_based/*_summary.json against reproduce_paper/results/truth.json -> reproduce_paper/results/table.csv
(one row per case and probe energy: K, band, relative error, error/band, phase, phase error and band in degrees)."""
import glob, json, os, sys
sys.path.insert(0, os.environ.get("TCF_BERW_SRC", "."))
import numpy as np
import tcf_berw as tb
from tcf_berw.core.Constants import hbarc as HB
T = json.load(open("reproduce_paper/results/truth.json"))["probes"]; rows = []
FAM = {"ws": "Woods-Saxon", "gauss": "Gaussian", "pb": "Perey-Buck"}
for f in sorted(glob.glob("reproduce_paper/results/calibration_based/*_summary.json")):
    name = os.path.basename(f)[:-13]; parts = name.split("_"); pot, Z, L = parts[0], int(parts[1][1:]), int(parts[2][1:])
    Rc = float(parts[3][2:]) if len(parts) > 3 else 1.0; base = "_".join(parts[:3])
    if base not in T: continue
    d = json.load(open(f)); s = tb.System(L=L, M_R=4.758193725444, Z1Z2=float(Z))
    ph = lambda E, K: float(np.degrees(tb.delta_from_K(np.array([K]), E / HB, L, s.M_R, s.alpha_c))[0])
    # Propagate the fitted uncertainty independently of the exact reference.
    phase_band = tb.load_K(f"reproduce_paper/results/calibration_based/{name}").phase_band_deg(d["probes_MeV"])
    for i, E in enumerate(d["probes_MeV"]):
        Kt, K, band = T[base]["K"][i], d["K"][i], d["band"][i]; dt = T[base]["phase_deg"][i]
        wrap = lambda x: abs((x + 90) % 180 - 90)
        rows.append(dict(case=name, interaction=FAM[pot], Z1Z2=Z, L=L, R_cal=Rc, E_MeV=E, J=d["J"], n_slices=d["hyper"]["n_slices"],
                         n_levels=d["hyper"]["n_levels"], K_true=Kt, K=K, post_sd=d["post_sd"][i], band=band,
                         rel_err=abs(K / Kt - 1), rel_band=band / abs(Kt), err_over_band=abs(K - Kt) / band, phase_true_deg=dt, phase_deg=ph(E, K),
                         phase_err_deg=wrap(ph(E, K) - dt), phase_band_deg=phase_band[i]))
keys = list(rows[0])
with open("reproduce_paper/results/table.csv", "w") as fh:
    fh.write(",".join(keys) + "\n"); fh.writelines(",".join(repr(float(r[k])) if isinstance(r[k], (float, np.floating)) else str(r[k]) for k in keys) + "\n" for r in rows)
print(len(rows), "rows")
