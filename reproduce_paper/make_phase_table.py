"""Summarize the two neutral extractions and the charged benchmarks (Table 1)."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
INTERACTIONS = {"ws": "Woods--Saxon", "gauss": "Gaussian", "pb": "Perey--Buck"}
ROUTES = [("calibration-free", 0), ("calibration-based", 0), ("calibration-based", 8)]


def errors(reference, interaction, method, charge):
    """Absolute phase errors modulo 180 degrees and relative errors in K."""
    phase, relative = [], []
    for wave in range(5):
        case = f"{interaction}_Z{charge}_L{wave}"
        path = DATA / method.replace("-", "_") / f"{case}_summary.json"
        result = json.loads(path.read_text())
        if result["probes_MeV"] != [10, 20, 30] or result["hyper"]["method"] != method:
            raise ValueError(f"Unexpected probes or method in {path}")
        for i in range(3):
            delta = result["phase_deg"][i] - reference[case]["phase_deg"][i]
            phase.append(abs((delta + 90) % 180 - 90))
            relative.append(abs(result["K"][i] / reference[case]["K"][i] - 1))
    return phase, relative


def main():
    truth = json.loads((DATA / "truth.json").read_text())["probes"]
    rows = []
    for pot, label in INTERACTIONS.items():
        values = [median(errors(truth, pot, *route)[0]) for route in ROUTES]
        rows.append(" & ".join([label] + [f"{v * 1e9:.2f}" for v in values]) + r" \\")
    for route in ROUTES:
        for group in [list(INTERACTIONS), ["gauss", "pb"]]:
            values = [v for pot in group for v in errors(truth, pot, *route)[1]]
            print(*route, *group, "median relative K error", f"{median(values):.4g}")
    table = r"""\begin{table}[tb]
\centering\small\setlength{\tabcolsep}{4pt}
\caption{Median absolute phase-shift errors in units of $10^{-9}$ degrees. Each entry combines $\ell=0$--$4$ at 10, 20 and 30~MeV (15 comparisons). The two neutral fits use identical levels for the Gaussian and Perey--Buck interactions. The calibration-free Woods--Saxon fits include additional trap frequencies.}
\label{tab:phasecomparison}
\begin{tabular}{lrrr}
\toprule
 & \multicolumn{2}{c}{Neutral} & Charged ($Z_1Z_2=8$) \\
\cmidrule(lr){2-3}
Interaction & Analytic $U$ & Calibrated $U$ & Calibrated $U$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    output = ROOT / "output" / "table_phase.tex"
    output.parent.mkdir(exist_ok=True)
    output.write_text(table)


if __name__ == "__main__":
    main()
