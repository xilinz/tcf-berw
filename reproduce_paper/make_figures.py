"""Paper figures from reproduce_paper/results/ (numpy, pandas, matplotlib only).  Run from the repository root:
    python reproduce_paper/make_figures.py            -> reproduce_paper/output/fig_*.pdf and .png
Inputs are produced by reproduce_paper/reproduce_case.py, reproduce_paper/truth_data.py,
reproduce_paper/collect.py reproduce_paper/consistency_collect.py and reproduce_paper/shallow_bound_states.py."""
import csv, glob, json, os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

RES = "reproduce_paper/results"; OUT = "reproduce_paper/output"; os.makedirs(OUT, exist_ok=True)
FS = (8, 7, 6)                                         # base / legend-annotation / ticks
mpl.rcParams.update({"font.size": FS[0], "axes.titlesize": FS[0], "axes.labelsize": FS[0], "legend.fontsize": FS[1],
                     "xtick.labelsize": FS[2], "ytick.labelsize": FS[2], "axes.spines.top": True, "axes.spines.right": True, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True,
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
                     "mathtext.fontset": "stix", "font.family": "STIXGeneral"})
LCOL = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]            # partial waves 0..4
ICOL = {"Woods-Saxon": "#1f4e79", "Gaussian": "#b8860b", "Perey-Buck": "#b2182b"}
SHOWN = ("Woods-Saxon", "Perey-Buck")   # Interactions in the main-text robustness comparison.
EXTR = "#d62728"


def letter(ax, s, dx=-0.13, dy=1.09):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=FS[0] + 2, fontweight="bold", va="bottom", ha="right")


def summary(case): return json.load(open(f"{RES}/calibration_based/{case}_summary.json"))


def table(case, kind):
    rows = list(csv.DictReader(open(f"{RES}/calibration_based/{case}_{kind}.csv")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


TRUTH = json.load(open(f"{RES}/truth.json")); TAB = pd.read_csv(f"{RES}/table.csv")


def truth_K(case, E):
    from scipy.interpolate import CubicSpline
    c = TRUTH["K_curve"][case]; return CubicSpline(c["E_MeV"], c["K"])(E)


def fig_workflow():
    fig = plt.figure(figsize=(7.2, 2.05)); ax = fig.add_axes([0.01, 0.02, 0.98, 0.96]); ax.set_axis_off()
    ax.set_xlim(-0.015, 1.015); ax.set_ylim(-0.02, 1.0)
    def box(x, y, w, h, text, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02", fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS[1], linespacing=1.35)
    def arrow(a, b, c="0.35"): ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.0))
    box(0.00, 0.22, 0.22, 0.56, "CALIBRATION\nseparable interaction\nin partial wave $\\ell$\nknown $\\mathcal{K}_{\\rm cal}$, same traps", "#e8f0f8", "#1f4e79")
    box(0.28, 0.30, 0.20, 0.40, "$U_{\\rm corr}(E,\\omega)=\\mathcal{K}_{\\rm cal}-U_0$\nfixed up to $P(E,\\omega^2)$\n(gauge freedom)", "#f1ecf7", "#5e3c99")
    box(0.53, 0.62, 0.225, 0.32, "APPLICATION\ntrapped levels $E_n(\\omega)$\nat several $\\omega$", "#e8f0f8", "#1f4e79")
    box(0.53, 0.05, 0.225, 0.44, "every level gives\n$\\mathcal{K}_{\\rm raw}=U_0+U_{\\rm corr}$\n$=\\mathcal{K}(E)+\\Sigma_{\\alpha\\geq0,\\beta\\geq1}\\,b^S_{\\alpha\\beta}E^{\\alpha}\\omega^{2\\beta}$", "#f5f5f5", "0.4")
    box(0.782, 0.18, 0.218, 0.58, "SEPARATION\n$\\omega^0$ part = free-space $\\mathcal{K}(E)$\n$\\omega^{2\\beta}$ parts = trap\ncontamination\n\nuncertainty from the fit\nand delete-one-$\\omega$", "#f1ecf7", "#5e3c99")
    arrow((0.22, 0.50), (0.28, 0.50)); arrow((0.48, 0.40), (0.53, 0.30)); arrow((0.6425, 0.62), (0.6425, 0.49)); arrow((0.755, 0.27), (0.782, 0.40))
    return fig


def fig_performance(case="ws_Z8_L0"):
    from scipy.interpolate import CubicSpline
    F13 = json.load(open(f"{RES}/fig13.json")); v = F13[case]; L = int(case.split("_L")[1])
    fig = plt.figure(figsize=(7.2, 2.55)); gs = fig.add_gridspec(1, 3, wspace=0.36, left=0.07, right=0.9, top=0.91, bottom=0.17)
    El = np.array(v["levels_E_MeV"]); om = np.array(v["levels_omega_MeV"]); Kr = np.array(v["levels_K_raw"]); pn = np.array(v["levels_phase_naive"])
    Ed = np.array(v["E_MeV"]); Kt = np.array(v["K_exact"]); Ke = np.array(v["K_extr"]); dK = np.array(v["K_band"])
    norm = mpl.colors.Normalize(om.min(), om.max()); cmap = plt.get_cmap("viridis")
    a1, a2, a3 = (fig.add_subplot(gs[0, j]) for j in range(3))
    a1.scatter(El, Kr, c=om, cmap=cmap, norm=norm, s=4, lw=0, zorder=2)
    a1.plot(Ed, Kt, color="k", lw=1.2, zorder=3, label="exact free-space $\\mathcal{K}$")
    a1.plot(Ed, Ke, color=EXTR, lw=1.0, ls=(0, (4, 2)), zorder=4, label="extracted ($\\omega\\to0$ part)")
    a1.set_xlabel("$E$ (MeV)"); a1.set_ylabel(f"$\\mathcal{{K}}$ (fm$^{{-{2 * L + 1}}}$)"); a1.legend(loc="upper left", handlelength=1.8, fontsize=FS[2])
    letter(a1, "a", dx=-0.2, dy=1.03)
    a2.scatter(El, pn, c=om, cmap=cmap, norm=norm, s=4, lw=0, zorder=2)
    a2.plot(v["full_E_MeV"], v["full_phase_exact"], color="k", lw=1.2, zorder=3, label="exact")
    a2.plot(Ed, v["phase_extr"], color=EXTR, lw=1.0, ls=(0, (4, 2)), zorder=4, label="extracted")
    a2.scatter([], [], c="0.5", s=6, lw=0, label="levels, trap ignored")
    a2.set_xlabel("$E$ (MeV)"); a2.set_ylabel(f"phase shift $\\delta_{L}$ (deg)"); a2.set_xlim(0, 41)
    a2.legend(loc="upper right", handlelength=1.8, fontsize=FS[2]); letter(a2, "b", dx=-0.2, dy=1.03)
    Kt_l = CubicSpline(Ed, Kt)(El); sc = np.abs(Kt).max()
    a3.scatter(El, np.abs(Kr - Kt_l) / sc, c=om, cmap=cmap, norm=norm, s=4, lw=0, zorder=2)
    a3.plot(Ed, np.abs(Ke - Kt) / sc, color=EXTR, lw=1.1, label="extracted $-$ exact")
    a3.plot(Ed, dK / sc, color=EXTR, lw=0.8, ls=":", label="its uncertainty")
    a3.set_yscale("log"); a3.set_ylim(1e-12, 1); a3.set_xlabel("$E$ (MeV)"); a3.set_ylabel("$|\\mathcal{K}-\\mathcal{K}_{\\rm exact}|\\,/\\,\\max|\\mathcal{K}_{\\rm exact}|$")
    a3.legend(loc="center right", fontsize=FS[2]); letter(a3, "c", dx=-0.24, dy=1.03)
    cax = fig.add_axes([0.915, 0.17, 0.012, 0.71]); cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax)
    cb.set_label("$\\omega$ (MeV)", fontsize=FS[1]); cb.ax.tick_params(labelsize=FS[2])
    return fig


def fig_calibration():
    D = json.load(open(f"{RES}/fig2.json"))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1.15, 1, 1], wspace=0.4, left=0.075,
                                                                           right=0.985, top=0.91, bottom=0.17))
    a = axs[0]; q = D["qc"]; E = np.array(q["E_MeV"]); rhs = np.array(q["rhs"], dtype=float); Ub = np.array(q["U_berw"])
    for p in q["poles_E_MeV"]: a.axvline(p, color="0.8", lw=0.6, ls=(0, (3, 2)), zorder=0)
    brk = np.r_[False, np.diff(np.sign(rhs)) != 0] & (np.abs(rhs) > 3)
    r = rhs.copy(); r[brk | (np.abs(rhs) > 3.0)] = np.nan; ub = Ub.copy(); ub[np.r_[False, np.abs(np.diff(Ub)) > 5] | (np.abs(Ub) > 3.0)] = np.nan
    a.plot(E, ub, color="0.55", lw=2.4, alpha=0.55, zorder=1, label="exact trap $U$ (BERW)")
    a.plot(E, r, color="#5e3c99", lw=1.0, zorder=2, label="$U_0+U_{\\rm corr}$ (calibrated)")
    a.plot(E, q["K_cal"], color="k", lw=1.2, zorder=3, label="$\\mathcal{K}_{\\rm cal}(E)$")
    a.plot(q["levels_E_MeV"], q["levels_K"], "o", ms=3.2, mfc=EXTR, mec="white", mew=0.4, zorder=4, label="calibration levels")
    a.set_ylim(-3.1, 3.1); a.set_yticks([-3, -2, -1, 0, 1, 2, 3]); a.set_xlim(0, 40); a.set_xlabel("$E$ (MeV)"); a.set_ylabel("fm$^{-1}$")
    # the frame stops at y = 3.1 (same data scale as before, when the axes ran to 5); the legend sits above it
    p0 = a.get_position(); h1 = p0.height * 6.2 / 8.1; a.set_position([p0.x0, p0.y0, p0.width, h1])
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=FS[2], handlelength=1.6, ncol=2, columnspacing=0.8,
             frameon=False, borderaxespad=0.15)

    letter(a, "a", dx=-0.16, dy=1.03 * p0.height / h1)
    b = axs[1]; rows = D["ucorr"]; om = np.array([r["omega_MeV"] for r in rows])
    norm = mpl.colors.Normalize(0.8, 6.3); cmap = plt.get_cmap("viridis")
    for r in rows:
        col = cmap(norm(r["omega_MeV"]))
        b.plot(r["Eg_MeV"], r["fit"], color=col, lw=1.0)
        b.plot(r["E_MeV"], r["U"], "o", ms=2.8, color=col, mec="none", label=f"{r['omega_MeV']:.1f}")
    b.set_xlabel("$E$ (MeV)"); b.set_ylabel("$U_{\\rm corr}=\\mathcal{K}_{\\rm cal}-U_0$ (fm$^{-1}$)")
    b.legend(title="$\\omega$ (MeV)", title_fontsize=FS[2], fontsize=FS[2], loc="best", handlelength=0.8, ncol=1)
    letter(b, "b", dx=-0.2, dy=1.03)
    c = axs[2]; B = D["berw"]
    for Et, mk, ms, filled in ((15, "o", 4.0, False), (25, "s", 3.0, True)):
        for tag, col in (("1.0", "#2e7d4f"),):
            v = B[f"R{tag}_E{Et}"]; x = np.array(v["omega_MeV"]); y = np.abs(np.array(v["dU"]))
            c.plot(x, y, mk, ms=ms, color=col, mfc=col if filled else "none", mew=0.7, ls="none")
    x = np.array([1.0, 7.0])
    for key, fac, ytxt in (("R1.0_E15", 0.6, 0.45),):
        v = B[key]; y0 = np.abs(v["dU"][0]) / v["omega_MeV"][0] ** 2
        c.plot(x, fac * y0 * x ** 2, color="0.5", lw=0.8); c.text(2.6, fac * y0 * 2.6 ** 2 * ytxt, "$\\propto\\omega^2$", color="0.4", fontsize=FS[1])
    c.set_xscale("log"); c.set_yscale("log"); c.set_xticks([1, 2, 4, 7]); c.set_xticklabels(["1", "2", "4", "7"]); c.minorticks_off()
    c.set_ylim(3e-5, 0.3); c.set_xlabel("$\\omega$ (MeV)"); c.set_ylabel("$|U_0+U_{\\rm corr}-U_{\\rm BERW}|$ (fm$^{-1}$)")
    c.legend(handles=[Line2D([], [], ls="none", marker="o", color="#2e7d4f", mfc="none", ms=4.0, label="$E=15$ MeV"),
                      Line2D([], [], ls="none", marker="s", color="#2e7d4f", ms=3.0, label="$E=25$ MeV")],
             fontsize=FS[2], loc="upper left", handlelength=0.8)
    letter(c, "c", dx=-0.22, dy=1.03)
    return fig


def fig_general_route():
    F13 = json.load(open(f"{RES}/fig13.json"))
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.6, 1, 1], hspace=0.56, wspace=0.30, left=0.085, right=0.985, top=0.95, bottom=0.085)
    a = fig.add_subplot(gs[0, :])
    for L in range(5):
        for Z, ls, lw, mfc in ((0, "--", 0.9, "white"), (8, "-", 1.3, None)):
            v = F13[f"ws_Z{Z}_L{L}"]
            a.plot(v["full_E_MeV"], v["full_phase_exact"], ls=ls, lw=lw, color=LCOL[L], zorder=2)
            a.plot(v["uniform_E_MeV"], v["uniform_phase_extr"], "o", ms=3.0, mfc=mfc or LCOL[L], mec=LCOL[L], mew=0.8, zorder=3)
        yl = F13[f"ws_Z8_L{L}"]["full_phase_exact"][-1] + {3: 4.0, 4: -4.0}.get(L, 0.0)
        a.text(40.6, yl, f"$\\ell={L}$", color=LCOL[L], fontsize=FS[1], va="center")
    v = F13["ws_Z8_L0"]; El = np.unique(np.round(v["levels_E_MeV"], 6))
    a.plot(El, np.full(El.size, -16.0), "|", color="0.45", ms=5, mew=0.5, zorder=1, clip_on=False)
    a.text(40.6, -16.0, "levels ($\\ell=0$, $Z_1Z_2=8$)", fontsize=FS[2], color="0.35", va="center")
    a.set_xlim(0, 48); a.set_ylim(-22, 185); a.set_xticks(range(0, 45, 5))
    a.set_xlabel("$E$ (MeV)"); a.set_ylabel("phase shift $\\delta$ (deg)")
    a.legend(handles=[Line2D([], [], color="k", ls="--", lw=0.9, label="exact, neutral"), Line2D([], [], color="k", lw=1.3, label="exact, $Z_1Z_2=8$"),
                      Line2D([], [], ls="", marker="o", mfc="white", mec="k", label="extracted, neutral"),
                      Line2D([], [], ls="", marker="o", mfc="k", mec="k", label="extracted, $Z_1Z_2=8$")],
             loc="upper right", bbox_to_anchor=(0.86, 1.0), ncol=2, handlelength=1.8, columnspacing=1.0)

    letter(a, "a", dx=-0.055, dy=1.07)
    for row, Z, lab in ((1, 0, "b"), (2, 8, "c")):
        for L in range(5):
            ax = fig.add_subplot(gs[row, L]); v = F13[f"ws_Z{Z}_L{L}"]
            E = np.array(v["E_MeV"]); e = np.array(v["phase_err"]); b = np.array(v["phase_band"])
            p = int(np.floor(np.log10(max(np.abs(e).max(), np.quantile(b, 0.9))))); u = 10.0 ** p
            ax.fill_between(E, -b / u, b / u, color=LCOL[L], alpha=0.22, lw=0)
            ax.plot(E, e / u, color=LCOL[L], lw=1.1)
            ax.axhline(0, color="0.5", lw=0.5, zorder=0)
            lim = 1.15 * max(np.abs(e).max(), np.quantile(b, 0.95)) / u; ax.set_ylim(-lim, lim); ax.set_xlim(0, 41)
            ax.set_xticks([0, 20, 40]); ax.tick_params(labelsize=FS[2])
            ax.text(0.0, 1.02, f"$\\ell={L}$", transform=ax.transAxes, fontsize=FS[1], color=LCOL[L], va="bottom", ha="left")
            ax.text(1.0, 1.02, f"$\\times10^{{{p}}}$ deg", transform=ax.transAxes, fontsize=FS[2], va="bottom", ha="right", color="0.3")
            if L == 0:
                ax.set_ylabel("$\\delta_{\\rm extr}-\\delta_{\\rm exact}$", fontsize=FS[1])
                letter(ax, lab, dx=-0.5, dy=1.14)
                ax.text(-0.44, 1.14, ("neutral" if Z == 0 else "$Z_1Z_2=8$"), transform=ax.transAxes, fontsize=FS[1], va="bottom", ha="left")
            if row == 2: ax.set_xlabel("$E$ (MeV)", fontsize=FS[1])
    fig.legend(handles=[mpl.patches.Patch(color="0.55", alpha=0.35, lw=0, label="jackknife uncertainty band"),
                        Line2D([], [], color="0.25", lw=1.1, label="extracted $-$ exact")],
               loc="center", bbox_to_anchor=(0.815, a.get_position().y0 - 0.058), ncol=2, fontsize=FS[1], handlelength=1.6, frameon=False)
    return fig


def fig_robustness():
    fig, a = plt.subplots(1, 1, figsize=(3.4, 2.6), gridspec_kw=dict(left=0.17, right=0.97, top=0.96, bottom=0.17))
    T = TAB[(TAB.R_cal == 1.0) & TAB.interaction.isin(SHOWN) & TAB.Z1Z2.isin([0, 8])]
    style = {0: dict(ls="--", marker="o", mfc="white"), 8: dict(ls="-", marker="o")}
    off = {"Woods-Saxon": -0.08, "Perey-Buck": 0.08}
    for inter, col in ((k, ICOL[k]) for k in SHOWN):
        for Z in (0, 8):
            g = T[(T.interaction == inter) & (T.Z1Z2 == Z)].groupby("L").rel_err.median()
            if g.empty: continue
            st = dict(style[Z]); mfc = st.pop("mfc", col)
            a.plot(g.index + off[inter], g.values, color=col, mfc=mfc, mec=col, ms=4, lw=1.0, **st)
    a.set_yscale("log"); a.set_ylim(1e-11, 1e-6); a.set_xticks(range(5)); a.set_xlabel("partial wave $\\ell$")
    a.set_ylabel("median relative error of $\\mathcal{K}$")
    h1 = [Line2D([], [], color=ICOL[k], lw=1.2, label=k + (" (nonlocal)" if k == "Perey-Buck" else " (local)")) for k in SHOWN]
    h2 = [Line2D([], [], color="k", ls="--", marker="o", mfc="white", ms=4, label="neutral"), Line2D([], [], color="k", marker="o", ms=4, label="$Z_1Z_2=8$")]
    a.legend(handles=h1 + h2, ncol=2, loc="upper left", handlelength=1.8, columnspacing=0.8)

    return fig


def fig_band_coverage():
    """Empirical coverage for all application systems and the synthetic sample."""
    real = TAB[TAB.R_cal == 1.0]
    synthetic = pd.read_csv(f"{RES}/consistency.csv")
    fig, ax = plt.subplots(figsize=(4.45, 3.05), gridspec_kw=dict(left=0.14, right=0.97, top=0.97, bottom=0.16))
    from math import erf
    x = np.logspace(-4, 1, 500)
    ax.plot(x, [erf(v / np.sqrt(2)) for v in x], color="0.58", ls="--", lw=1, label="Gaussian reference")

    def cdf(z, **kw):
        z = np.sort(np.asarray(z))
        ax.step(np.r_[0.00001, z, 10], np.r_[0, np.arange(1, len(z) + 1) / len(z), 1], where="post", **kw)

    cdf(synthetic.err_over_band, color="0.2", lw=1.25, label=f"Synthetic (n={len(synthetic)})")
    for (inter, col), style in zip(ICOL.items(), ("-", "-.", ":")):
        z = real[real.interaction == inter].err_over_band
        cdf(z, color=col, ls=style, lw=1.35, label=f"{inter} (n={len(z)})")
    for v in (1, 2):
        ax.axvline(v, color="0.8", lw=0.8, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 10)
    ax.set_ylim(0, 1.025)
    ax.set_xlabel(r"$|\widehat{\mathcal{K}}-\mathcal{K}_{\rm exact}|\,/\,\sigma_{\mathcal{K}}$")
    ax.set_ylabel("Cumulative fraction")
    ax.legend(loc="upper left", fontsize=FS[1])
    return fig


def fig_ere_contamination(cases=("ws_Z0_L0", "ws_Z8_L0", "ws_Z8_L2", "pb_Z8_L1")):
    titles = {"ws_Z0_L0": "WS, neutral, $\\ell$=0", "ws_Z8_L0": "WS, $Z_1Z_2=8$, $\\ell$=0",
              "ws_Z8_L2": "WS, $Z_1Z_2=8$, $\\ell$=2", "pb_Z8_L1": "PB, $Z_1Z_2=8$, $\\ell$=1"}
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.8), sharex="col", gridspec_kw=dict(hspace=0.22, wspace=0.38, left=0.08, right=0.9, top=0.92, bottom=0.16))
    allw = np.concatenate([table(c, "levels")["omega_MeV"] for c in cases]); norm = mpl.colors.Normalize(allw.min(), allw.max()); cmap = plt.get_cmap("viridis")
    for j, c in enumerate(cases):
        lv, cv = table(c, "levels"), table(c, "curve"); Kt = truth_K(c, lv["E_MeV"]); sc = np.sqrt(np.mean(Kt ** 2))
        a, b = axs[0, j], axs[1, j]
        a.scatter(lv["E_MeV"], lv["K_raw"], c=lv["omega_MeV"], cmap=cmap, norm=norm, s=2.5, lw=0)
        a.plot(cv["E_MeV"], truth_K(c, cv["E_MeV"]), color="k", lw=1.1); a.plot(cv["E_MeV"], cv["K_free"], color=EXTR, lw=0.9, ls=(0, (4, 2)))
        b.scatter(lv["E_MeV"], np.abs(lv["K_raw"] - Kt) / sc, c=lv["omega_MeV"], cmap=cmap, norm=norm, s=2.5, lw=0)
        b.scatter(lv["E_MeV"], np.abs(lv["residual"]) / sc, color="0.55", s=2.0, lw=0)
        b.plot(cv["E_MeV"], np.abs(cv["K_free"] - truth_K(c, cv["E_MeV"])) / sc, color=EXTR, lw=1.0)
        b.plot(cv["E_MeV"], cv["band"] / sc, color=EXTR, lw=0.7, ls=":")
        b.set_yscale("log"); b.set_ylim(1e-12, 3); b.set_xlabel("$E$ (MeV)"); a.set_title(titles[c], fontsize=FS[1]); letter(a, "abcd"[j], dx=-0.16, dy=1.1)
        if j: b.tick_params(labelleft=False)
    axs[0, 0].set_ylabel("$\\mathcal{K}$ (fm$^{-(2\\ell+1)}$)"); axs[1, 0].set_ylabel("$|\\Delta\\mathcal{K}|\\,/\\,{\\rm rms}\\,\\mathcal{K}$")
    cax = fig.add_axes([0.915, 0.14, 0.012, 0.78]); cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax); cb.set_label("$\\omega$ (MeV) of the raw levels $\\mathcal{K}_{\\rm raw}$", fontsize=FS[1])
    fig.legend(handles=[Line2D([], [], color="k", lw=1.1, label="exact free-space $\\mathcal{K}$"), Line2D([], [], color=EXTR, ls=(0, (4, 2)), label="extracted $\\mathcal{K}$ ($\\omega\\to0$ part)"),
                        Line2D([], [], ls="", marker="o", ms=3, color="0.55", label="level residual after the fit"), Line2D([], [], color=EXTR, lw=1.0, label="extracted $-$ exact"),
                        Line2D([], [], color=EXTR, lw=0.7, ls=":", label="quoted uncertainty")], loc="lower center", ncol=5, fontsize=FS[1], handlelength=1.6)
    return fig


def fig_cv(case="ws_Z8_L0"):
    """The cross-validated choice and the jackknife replicates of one full fit (results/cv_ws_Z8_L0.json,
    reproduce_paper/cv_data.py)."""
    d = json.load(open(f"{RES}/cv_{case}.json")); ch = d["choice"]
    fig, axs = plt.subplots(1, 5, figsize=(7.2, 1.9), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.35], wspace=0.45,
                                                                     left=0.085, right=0.99, top=0.95, bottom=0.25))
    labels = dict(J="white term $J$", A_step="$\\log_{10}(A/A_{\\rm seed})$", r="energy rate $r$", rho="trap rate $\\rho$")
    for a, name in zip(axs, ("J", "A_step", "r", "rho")):
        x, y = (np.array(v, float) for v in d["profiles"][name]); m = np.isfinite(y)
        if name == "J":                                   # J = 0 is on the grid: categorical axis
            pos = np.arange(len(x)); a.plot(pos[m], y[m], "o-", ms=2.5, lw=0.9, color="0.3")
            a.axvline(int(np.argmin(np.abs(x - ch["J"]))), color=EXTR, lw=0.9, ls="--")
            a.set_xticks(pos); a.set_xticklabels(["0" if v == 0 else f"$10^{{{int(round(np.log10(v)))}}}$" for v in x], fontsize=FS[1], rotation=45)
        else:
            a.plot(x[m], y[m], "o-", ms=2.5, lw=0.9, color="0.3"); a.axvline(ch[name], color=EXTR, lw=0.9, ls="--")
            a.set_yscale("log")
            if name != "A_step": a.set_xscale("log")
        a.set_xlabel(labels[name])
    axs[0].set_ylabel("$L/L_{\\min}$")
    a = axs[4]; K = np.array(d["K"]); band = np.array(d["band"]); Ke = np.array(d["K_exact"]); Kr = np.array(d["K_replicates"])
    for i, E in enumerate(d["probes_MeV"]):
        a.plot(np.full(len(Kr), i - 0.12), (Kr[:, i] / K[i] - 1) * 1e9, "o", ms=1.8, color="0.55")
        a.errorbar(i + 0.15, 0.0, yerr=band[i] / abs(K[i]) * 1e9, fmt="s", ms=2.5, color="#1f4e79", capsize=2, lw=0.9)
        a.plot(i + 0.15, (Ke[i] / K[i] - 1) * 1e9, "*", ms=5, color=EXTR)
    a.set_xticks(range(len(d["probes_MeV"]))); a.set_xticklabels([f"{E:g}" for E in d["probes_MeV"]])
    a.set_xlabel("$E$ (MeV)"); a.set_ylabel("$\\mathcal{K}/\\hat{\\mathcal{K}}-1$ ($10^{-9}$)")
    return fig



def fig_shallow():
    """Lowest neutral s-wave branch and paired phase errors in Fig. S4."""
    root = f"{RES}/shallow_bound_states"
    scores = pd.read_csv(f"{root}/binding_energies.csv").set_index(["case", "poles", "mode"])
    case = "ws_Z0_L0"
    row = scores.loc[(case, 151, "full")]
    with np.load(f"{root}/{case}/levels.npz") as levels:
        E, w, branch = levels["E_MeV"], levels["omega_MeV"], levels["branch"]
    keep = np.isin(w, np.unique(w)[:int(row.frequencies)])
    if keep.sum() != row.levels:
        raise ValueError("Unexpected neutral s-wave level selection")
    red, green, grey = "#B94815", "#047564", "#89939b"
    with mpl.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                         "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "axes.linewidth": .7, "xtick.direction": "in", "ytick.direction": "in"}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.75, 2.83), gridspec_kw={"width_ratios": [1.05, 1]})
        fig.subplots_adjust(left=.076, bottom=.196, right=.981, top=.865, wspace=.55)
        a.axhspan(-2.6, 0, color="#eef6f4")
        a.axhline(0, color=".25", lw=.8, ls="--")
        for subset, color, marker in [(~branch, grey, "o"), (branch & (E>0), red, "o"), (E<0, green, "s")]:
            j = keep & subset
            a.scatter(w[j], E[j], s=7 if color == grey else 10, color=color, marker=marker, lw=0)
        a.scatter(0, -row.reference_MeV, color="k", marker="*", s=64, zorder=4)
        a.text(.28, -row.reference_MeV, r"$-B$", va="center", fontsize=10)
        a.set(xlim=(-.45, 8), ylim=(-2.6, 6.5), xticks=np.arange(0, 9, 2), yticks=np.arange(-2, 7, 2),
              xlabel=r"$\omega$ (MeV)", ylabel=r"$E$ (MeV)")
        a.set_title(r"(a)  Neutral $s$ wave", loc="left")
        b.set_title("(b)  Low-energy scattering", loc="left")
        b.set(xscale="log", xlim=(3.6e-9, 7e-7), ylim=(-.44, 4.1), xlabel="RMS phase-shift error (degrees)")
        b.set_yticks([3, 2, 1, 0], ["Neutral $s$", "Neutral $p$", "Charged $s$, 151", "Charged $s$, 301"], fontsize=10)
        b.tick_params(axis="y", length=0)
        b.grid(axis="x", which="major", color=".84", lw=.6)
        pairs = [(case, 151), ("ws_Z0_L1", 151), ("gauss_Z8_L0", 151), ("gauss_Z8_L0", 301)]
        for i, pair in enumerate(pairs):
            points = []
            for j, mode in enumerate(("positive", "full")):
                error = scores.loc[(*pair, mode), "phase_rms_deg"]
                points.append((error, 3-i+.115-.23*j))
                b.scatter(*points[-1], s=28, marker=["o","s"][j], color=[red,green][j], zorder=4,
                          label=["Positive only", "All levels"][j] if i == 0 else None)
            b.plot(*zip(*points), color=".46", lw=1.05, zorder=2)
        b.legend(loc="upper center", ncol=2, frameon=False, columnspacing=.85, handletextpad=.2,
                 handlelength=1.1, fontsize=10)
    return fig


if __name__ == "__main__":
    for name, f in (("fig_workflow", fig_workflow), ("fig_performance", fig_performance), ("fig_calibration", fig_calibration),
                    ("fig_general_route", fig_general_route), ("fig_robustness", fig_robustness), ("fig_band_coverage", fig_band_coverage),
                    ("fig_ere_contamination", fig_ere_contamination), ("fig_cv", fig_cv), ("fig_shallow", fig_shallow)):
        fig = f(); fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig); print("wrote", name)
