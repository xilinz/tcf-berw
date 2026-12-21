"""reproduce_paper/results/table.csv -> reproduce_paper/output/table_cases.tex (Table S3: every application system, finite-range calibration)."""
import os
import csv
import pandas as pd
T = pd.read_csv("reproduce_paper/results/table.csv"); T = T[T.R_cal == 1.0]
def wrange(case):
    w = sorted({float(r["omega_MeV"]) for r in csv.DictReader(open(f"reproduce_paper/results/calibration_based/{case}_levels.csv"))})
    return f"{w[0]:.1f}--{w[-1]:.2f}"
e = lambda v: f"{v:.1e}".replace("e-0", "e-").replace("e+0", "e+")
def sci(v):
    if v == 0:
        return "$0$"
    m, x = e(v).split("e"); return f"${m}\\!\\times\\!10^{{{int(x)}}}$"
lines = [r"\begin{table}[!htbp]", r"\centering\footnotesize", r"\caption{The 40 scattering benchmarks with the generic finite-range calibration. We list the number of trap frequencies $n_\omega$ and their range $\omega$ (MeV), number of levels $n_E$, the noise level $J$ chosen by cross-validation, the relative error of the extracted $\mathcal{K}$ and the error in units of the quoted uncertainty $\sigma$ at 10, 20 and 30~MeV.}\label{tab:cases}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrrcrrlllccc}", r"\hline", r"interaction & $Z_1Z_2$ & $\ell$ & $n_\omega$ & $\omega$ (MeV) & $n_E$ & $J$ & \multicolumn{3}{c}{relative error of $\mathcal{K}$} & \multicolumn{3}{c}{error / $\sigma$} \\",
         r" & & & & & & & 10 & 20 & 30~MeV & 10 & 20 & 30~MeV \\", r"\hline"]
order = {"Woods-Saxon": 0, "Gaussian": 1, "Perey-Buck": 2}
for (inter, Z, L), g in sorted(T.groupby(["interaction", "Z1Z2", "L"]), key=lambda k: (order[k[0][0]], [0, 8, 4].index(k[0][1]), k[0][2])):
    g = g.sort_values("E_MeV"); r0 = g.iloc[0]
    label = inter.replace("-", "--")
    lines.append(f"{label} & {Z} & {L} & {int(r0.n_slices)} & {wrange(r0.case)} & {int(r0.n_levels)} & {sci(r0.J)} & " + " & ".join(sci(v) for v in g.rel_err)
                 + " & " + " & ".join(f"{v:.2f}" if v < 100 else sci(v) for v in g.err_over_band) + r" \\")
lines += [r"\hline", r"\end{tabular}}", r"\end{table}"]
os.makedirs("reproduce_paper/output", exist_ok=True)
open("reproduce_paper/output/table_cases.tex", "w").write("\n".join(lines) + "\n"); print(T["case"].nunique(), "rows")
