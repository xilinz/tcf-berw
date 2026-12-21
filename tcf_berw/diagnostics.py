"""Diagnostics of a full fit: the cross-validated choice of (J, A, r, rho) and the jackknife replicates.

    table = tb.cv_table(res)        # cross-validation profiles, the choice, replicate choices and K
    fig = tb.plot_cv(res)           # the profiles and the replicates' K at the probe energies

What to look for.  Each profile is the lowest cross-validation loss found at each value of one hyperparameter (over the
evaluated values of the other three), relative to the minimum.  A choice in the interior of a profile with a clear
minimum is the normal case; a choice at the edge of its grid is reported in res.hyper['alerts'].  A flat profile
means the data do not distinguish those values, and the jackknife, which redoes the choice in every replicate,
includes that freedom in the band.  The replicate panel shows K of the delete-one-trap-frequency replicates relative
to K: a single replicate far from the rest points to one trap frequency that pulls the fit.
"""
from __future__ import annotations

import numpy as np

_NAMES = ("J", "A_step", "r", "rho")


def _sel(res):
    if getattr(res, "selection", None) is None:
        raise ValueError("this is a quick fit (no cross-validation, no jackknife); run the full fit (order=None)")
    return res.selection


def cv_table(res):
    """The cross-validated choice of a full fit:
      profiles   {name: (values, relative loss)} for J, A_step (= log10 A/A_seed), r, rho: the lowest loss over the
                 evaluated keys at each grid value divided by the overall minimum (NaN where none was evaluated)
      choice     {J, A, A_step, r, rho, cv_loss, on_edge}
      replicates per trap frequency (MeV): its re-chosen (J, A_step, r, rho) and K at the probes (fm^-(2L+1))
      n_evals, n_reselected"""
    s = _sel(res); g = s.grid; vals = (g.J, g.lA, g.r, g.rho); best = s.loss
    prof = {}
    for d, name in enumerate(_NAMES):
        low = np.full(len(vals[d]), np.nan)
        for k, v in s.evaluated.items():
            low[k[d]] = v if np.isnan(low[k[d]]) else min(low[k[d]], v)
        prof[name] = (np.asarray(vals[d], float), low / best)
    ws = np.unique(res.levels["omega_MeV"])
    with _quiet():
        Kr = res.free.replicates(res.probes_MeV)
    reps = [dict(omega_MeV=float(w), J=g.J[k[0]], A_step=g.lA[k[1]], r=g.r[k[2]], rho=g.rho[k[3]], K=Kr[i].tolist())
            for i, (w, k) in enumerate(zip(ws, s.rep_keys))]
    return dict(profiles=prof, choice=dict(J=s.J, A=s.A, A_step=s.A_step, r=s.r, rho=s.rho, cv_loss=s.loss,
                                           on_edge=s.on_edge),
                replicates=reps, n_evals=len(s.evaluated), n_reselected=s.n_reselected)


def plot_cv(res, K_exact=None):
    """Four cross-validation profiles (relative loss against J, log10 A/A_seed, r, rho; the choice marked) and the
    jackknife replicates' K at the probe energies relative to K, with the band (and the exact K if K_exact, at
    res.probes_MeV, is given).  Returns the matplotlib Figure."""
    import matplotlib.pyplot as plt
    t = cv_table(res); ch = t["choice"]
    fig, axs = plt.subplots(1, 5, figsize=(13.0, 2.8), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.3]))
    labels = dict(J="noise level J", A_step=r"$\log_{10} A/A_{\rm seed}$", r="energy rate r", rho=r"trap rate $\rho$")
    for ax, name in zip(axs, _NAMES):
        x, y = t["profiles"][name]; m = np.isfinite(y)
        ax.plot(x[m], y[m], "o-", ms=3, lw=1, color="0.3")
        ax.axvline(ch[name], color="C3", lw=1, ls="--")
        ax.set_yscale("log"); ax.set_xlabel(labels[name])
        if name != "A_step": ax.set_xscale("log")
    axs[0].set_ylabel("CV loss / minimum")
    ax = axs[4]; K = np.asarray(res.K_probe, float); band = np.asarray(res.band_probe, float)
    Kr = np.array([r["K"] for r in t["replicates"]])
    for i, E in enumerate(res.probes_MeV):
        ax.plot(np.full(len(Kr), i), Kr[:, i] / K[i] - 1, "o", ms=2.5, color="0.5", alpha=0.7)
        ax.errorbar(i + 0.25, 0.0, yerr=band[i] / abs(K[i]), fmt="s", ms=3, color="C0", capsize=2)
        if K_exact is not None:
            ax.plot(i + 0.25, np.asarray(K_exact, float)[i] / K[i] - 1, "*", ms=6, color="C3")
    ax.set_xticks(range(len(res.probes_MeV))); ax.set_xticklabels([f"{E:g} MeV" for E in res.probes_MeV])
    ax.set_ylabel("replicate K / K - 1"); ax.axhline(0, color="0.8", lw=0.8)
    fig.tight_layout()
    return fig


def _quiet():
    from .extract import _quiet_range
    return _quiet_range()
