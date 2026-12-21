"""reproduce_paper/results/berw_route.json + reproduce_paper/results/calibration_free/*_levels.csv -> reproduce_paper/output/table_berw.tex (the calibration-free method for
neutral systems, Supplement Sec. S7)."""
import os
import csv
import json

t = json.load(open("reproduce_paper/results/berw_route.json"))
NAME = dict(ws="Woods--Saxon", gauss="Gaussian", pb="Perey--Buck")
def sci(x):
    if x == 0:
        return "$0$"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\!\\times\\!10^{{{int(e)}}}$"
rows = []
for pot in ("ws", "gauss", "pb"):
    for L in range(5):
        k = f"{pot}_Z0_L{L}"; v = t[k]
        om = sorted({float(r["omega_MeV"]) for r in csv.DictReader(open(f"reproduce_paper/results/calibration_free/{k}_levels.csv"))})
        rows.append(" & ".join([NAME[pot], str(L), str(v["n_slices"]), f"{om[0]:.1f}--{om[-1]:.3g}", str(v["n_levels"]),
                                str(v["calibration_route"]["n_levels"]), sci(v["J"])] + [sci(x) for x in v["rel_err"]]
                               + [f"{x:.2f}" for x in v["err_over_band"]]) + r" \\")
head = r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{The calibration-free method for the neutral application systems (Sec.~\ref{sec:berw}): number of trap frequencies $n_\omega$ and their range, number of levels $n_E$ used (and, for comparison, the number used by the calibration-based method in Table~\ref{tab:cases}), the noise level $J$ chosen by cross-validation, the relative error of the extracted $\mathcal{K}$ and the error in units of the quoted uncertainty $\sigma$ at 10, 20 and 30~MeV.}\label{tab:berw}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrcrrlllllccc}
\hline
interaction & $\ell$ & $n_\omega$ & $\omega$ (MeV) & $n_E$ & $n_E$ (Table~\ref{tab:cases}) & $J$ & \multicolumn{3}{c}{relative error of $\mathcal{K}$} & \multicolumn{3}{c}{error / $\sigma$} \\
 & & & & & & & 10 & 20 & 30~MeV & 10 & 20 & 30~MeV \\
\hline"""
os.makedirs("reproduce_paper/output", exist_ok=True)
open("reproduce_paper/output/table_berw.tex", "w").write(head + "\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}}\n\\end{table}\n")
print(len(rows), "rows")
