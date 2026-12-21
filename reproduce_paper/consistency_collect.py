"""Self-consistency test (synthetic data drawn from the regularization at the real-data choice; consistency_case.py) -> reproduce_paper/results/consistency.csv."""
import glob, json
import numpy as np
rows = []
for f in sorted(glob.glob("reproduce_paper/results/consistency/*.json")):
    d = json.load(open(f)); K, Kt = np.array(d["K"]), np.array(d["K_true"]); band = np.array(d["band"])
    for i, E in enumerate((10.0, 20.0, 30.0)):
        rows.append(f"{d['pot']},{d['Z']},{d['L']},{d['draw']},{E},{d['J']},{float(abs(K[i] / Kt[i] - 1))!r},{float(band[i] / abs(Kt[i]))!r},{float(abs(K[i] - Kt[i]) / band[i])!r}")
open("reproduce_paper/results/consistency.csv", "w").write("pot,Z1Z2,L,draw,E_MeV,J,rel_err,rel_band,err_over_band\n" + "\n".join(rows) + "\n")
print(len(rows), "self-consistency cells")
