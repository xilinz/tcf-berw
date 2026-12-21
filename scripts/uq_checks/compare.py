"""Run from the repository root after scripts/uq_checks/case.py.  Compare: default (per-fold CV) vs stored paper fits; wide vs default; jackfull vs default."""
import json, glob, os
import numpy as np
PF = dict(J=(0.0, 1e-12, 1e-11, 1e-10, 1e-9), lA=(-6, -4, -2, 0, 2, 4, 6, 8, 12, 16, 20),
          r=(0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7), rho=(1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0))
out = {m: {json.load(open(f))["case"]: json.load(open(f)) for f in glob.glob(f"uq_checks_out/*_{m}.json")}
       for m in ("default", "wide", "jackfull")}
def stored(c):
    d = json.load(open(f"reproduce_paper/results/calibration_based/{c}_summary.json")); h = d["hyper"]
    Kt = np.array(json.load(open(f"uq_checks_out/{c}_default.json"))["K_true"]) if c in out["default"] else None
    return d, h, Kt
lines = ["## default (per-fold CV) vs stored", "case | same choice | stored relerr 10/20/30 | new relerr | stored err/band | new err/band"]
same = 0; rs, rn, bs, bn = [], [], [], []
for c, o in sorted(out["default"].items()):
    d, h, Kt = stored(c)
    key_s = (h["J"], h["A_step"], h["r"], h["rho"]); key_n = (o["J"], o["A_step"], o["r"], o["rho"])
    sm = all(a == b for a, b in zip(key_s, key_n)); same += sm
    es = np.abs(np.array(d["K"]) / Kt - 1); eb = np.abs(np.array(d["K"]) - Kt) / np.array(d["band"])
    rs += list(es); rn += o["rel_err"]; bs += list(eb); bn += o["err_over_band"]
    lines.append(f"{c} | {'yes' if sm else 'no ' + str(key_s) + '->' + str(key_n)} | " + " ".join(f"{x:.1e}" for x in es) + " | "
                 + " ".join(f"{x:.1e}" for x in o["rel_err"]) + " | " + " ".join(f"{x:.2f}" for x in eb) + " | " + " ".join(f"{x:.2f}" for x in o["err_over_band"]))
n = len(out["default"])
if n:
    lines.append(f"\n{n} systems: same choice {same}; median relerr stored {np.median(rs):.2e} new {np.median(rn):.2e}; max {max(rs):.2e} / {max(rn):.2e}; "
                 f"within 1 band stored {np.mean(np.array(bs) <= 1):.3f} new {np.mean(np.array(bn) <= 1):.3f}; within 2: {np.mean(np.array(bs) <= 2):.3f} / {np.mean(np.array(bn) <= 2):.3f}; max err/band {max(bs):.2f} / {max(bn):.2f}")
    lines.append("edges (new): " + str({k: sum(o["on_edge"][k] for o in out["default"].values()) for k in ("J", "A", "r", "rho")})
                 + f", any edge {sum(any(o['on_edge'].values()) for o in out['default'].values())}")
for m in ("jackfull", "wide"):
    lines.append(f"\n## {m} vs default\ncase | key default -> {m} | relerr default | relerr {m} | band ratio {m}/default | err/band {m} | reselected default/{m}")
    for c, o in sorted(out[m].items()):
        b = out["default"].get(c)
        if b is None: continue
        lines.append(f"{c} | {b['key']} -> {o['key']} | " + " ".join(f"{x:.1e}" for x in b["rel_err"]) + " | " + " ".join(f"{x:.1e}" for x in o["rel_err"])
                     + " | " + " ".join(f"{x / y:.2f}" for x, y in zip(o["band"], b["band"])) + " | " + " ".join(f"{x:.2f}" for x in o["err_over_band"])
                     + f" | {b['n_reselected']}/{o['n_reselected']}")
open("uq_checks_out/compare.md", "w").write("\n".join(lines) + "\n")
print("\n".join(l for l in lines if not l.startswith(("case", "##")) and "|" not in l))
