"""Calibration transfer errors (Supplement S3 and docs/PROCEDURE.md).

The calibration spectra determine the covariance parameters independently of
the application levels and the exact free-space reference.

Objects
-------
CalSlices          per-omega calibration points on the common energy variable t = 2(E - E_lo)/(E_cap - E_lo) - 1,
                   per-slice Chebyshev coefficient spectra c_a (degree min(n - 3, spectrum_limit)) and the production degree.
precision_floor    uncorrelated floor: median |c_a / c_0| over the last three coefficients of rich slices (spectrum degree >= 8,
                   i.e. at least 11 calibration levels).
size_floor         prior size of an omitted order a on slice w: own |c_a/c_0| if resolved above 3 x floor, else signed linear extrapolation over the <= 4 nearest lower slices resolving it (max of the linear prediction and
                   the median magnitude); None when no slice resolves it.
cross_omega_fit    profile likelihood of one group's slice residuals over the correlation length ell (MeV) and amplitude
                   kappa of the omitted orders across omega.
cross_omega_fit_groups  the same, separately for each group of slices (see below).
nuisance           (G, D): omitted-order columns at the application points, correlated across omega by
                   exp(-(w - w')^2 / 2 ell^2) within a group, amplitude kappa, plus the uncorrelated floor D.

Groups of slices.  Slices on the common energy interval [E_lo, E_cap] form group 0.  Slices extended by cal_levels_min
form group 1: each has its own interval [E_lo, E_top(w)], so its order-a Chebyshev coefficient is a different quantity
from the order-a coefficient of a group-0 slice.  The omitted orders are therefore not correlated across the two
groups, and each group has its own (ell, kappa).  Without this separation the added slices' large transfer errors are
read, through the assumed correlation, as information on the group-0 calibration errors, and the extraction loses
accuracy (docs/CAL_WINDOW_STUDY.md).  Without extended slices there is only group 0 and nothing changes.
"""
from __future__ import annotations

import dataclasses as dc

import numpy as np

from ..core.Constants import hbarc as HB

cheb = np.polynomial.chebyshev

A_MAX = 30            # coefficient spectrum length per slice

RICH_DEGREE = 8       # slices whose spectrum defines the floor
ELLS_MEV = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 1e4)
KAPS = np.geomspace(0.1, 10, 81)
EVREL = 1e-10


@dc.dataclass
class CalSlices:
    """Calibration slices on the common interval.  E in natural units (fm^-1)."""
    sl: dict             # omega -> (E_sorted, Ucorr_sorted)
    E_lo: float
    E_cap: float
    coef: dict           # omega -> Chebyshev coefficients (len = min(n-3, spectrum_limit) + 1), slices with n >= 5
    degree: dict         # omega -> production degree used by the calibrator on that slice
    scale: float         # response scale s (application response = (U0 + U_cal)/s)
    E_top: dict = None   # omega -> upper end of an extended calibration window (cal_levels_min); else E_cap

    @property
    def last_omitted(self):
        """Include all orders that can pass the resolution test in size_floor."""
        return max((len(c) - 3 for c in self.coef.values()), default=0)

    def tm(self, E):
        return 2 * (np.asarray(E, float) - self.E_lo) / (self.E_cap - self.E_lo) - 1

    def tmw(self, E, w):
        """t on slice w: the common interval [E_lo, E_cap], or [E_lo, E_top(w)] for an extended slice."""
        top = self.E_top.get(float(w), self.E_cap) if self.E_top else self.E_cap
        return 2 * (np.asarray(E, float) - self.E_lo) / (top - self.E_lo) - 1

    def group(self, w):
        """0 for a slice on the common interval, 1 for a slice extended by cal_levels_min."""
        return int(bool(self.E_top) and float(w) in self.E_top)

    @property
    def groups(self):
        return sorted({self.group(w) for w in self.sl})

    @property
    def ws(self):
        return sorted(self.coef)

    @classmethod
    def build(cls, slices: dict, degree: dict, scale: float, E_cap: float, E_top: dict = None):
        """slices: omega -> (E, Ucorr) already restricted to the fitting window.  E_top: omega -> window top of
        extended slices (cal_levels_min); their t runs over [E_lo, E_top]."""
        sl = {float(w): (np.asarray(E, float), np.asarray(U, float)) for w, (E, U) in slices.items()}
        E_lo = min(E.min() for E, _ in sl.values() if len(E))
        E_top = {float(w): float(t) for w, t in E_top.items()} if E_top else None
        top = lambda w: E_top.get(w, E_cap) if E_top else E_cap
        tm = lambda E, w: 2 * (np.asarray(E, float) - E_lo) / (top(w) - E_lo) - 1
        # Reserve three diagnostic coefficients beyond the largest fitted
        # degree where data permit. The last two cannot set an amplitude.
        spectrum_limit = max(A_MAX, max(degree.values(), default=0) + 3)
        coef = {w: np.linalg.lstsq(cheb.chebvander(tm(E, w), min(len(E) - 3, spectrum_limit)), U, rcond=None)[0]
                for w, (E, U) in sl.items() if len(E) >= 5}
        return cls(sl=sl, E_lo=float(E_lo), E_cap=float(E_cap), coef=coef,
                   degree={float(w): int(d) for w, d in degree.items()}, scale=float(scale), E_top=E_top)


def precision_floor(cs: CalSlices, rich_degree: int = RICH_DEGREE):
    """(floor, n_rich).  Median |c_a/c_0| over the last three coefficients of every slice whose coefficient spectrum
    (degree min(n - 3, spectrum_limit) for n calibration levels; CalSlices.build) has degree >= rich_degree = 8, i.e. n >= 11.
    Returns (None, 0) when no slice is rich enough -- the caller must then supply a floor or accept an upper bound."""
    vals = [np.abs(c[-3:] / c[0]) for c in cs.coef.values() if len(c) - 1 >= rich_degree]
    if not vals:
        return None, 0
    return float(np.median(np.concatenate(vals))), len(vals)


def floor_upper_bound(cs: CalSlices):
    """Fallback when no slice reaches the plateau: the smallest per-slice median |c_a/c_0| of the last three
    coefficients -- the floor cannot be larger than what the richest slice still resolves."""
    if not cs.coef:
        raise ValueError("Insufficient calibration data to estimate the noise floor. Provide at least "
                         "one frequency with five or more calibration points in the transfer fit "
                         "(including the optional point above the window), add lower trap frequencies, "
                         "or supply an independently justified floor.")
    return float(min(np.median(np.abs(c[-3:] / c[0])) for c in cs.coef.values()))


def size_floor(coef, ws_sorted, w, a, thr):
    """Relative size |c_a / c_0| of the a-th Chebyshev coefficient of the calibration fit on slice w: from the
    frequency itself if resolved. Exclude the last two coefficients and require
    |c_a| > thr |c_0|. Otherwise extrapolate signed ratios from up to four
    lower frequencies and use the larger of the absolute prediction and the
    median magnitude. Return None if the order is unresolved throughout."""
    res = lambda c, a: (a <= len(c) - 3) and abs(c[a]) > thr * abs(c[0])
    own = coef.get(float(w))
    if own is not None and res(own, a):
        return abs(own[a] / own[0])
    cand = [x for x in ws_sorted if x < w - 1e-12 and res(coef[x], a)]
    if not cand:
        return None
    w4 = np.array(sorted(cand, key=lambda x: -x)[:4]); r4 = np.array([coef[x][a] / coef[x][0] for x in w4])
    m_a = float(np.polyval(np.polyfit(w4, r4, 1), w)) if np.ptp(w4) > 0 else float(r4[0])
    return max(abs(m_a), float(np.median(np.abs(r4))))


def _per_group(x):
    return (lambda g: x[g]) if isinstance(x, dict) else (lambda g: x)


def nuisance(cs: CalSlices, E_app, w_app, ell_mev, kappa, floor, deg_override=None):
    """G (n x r, sqrt-prior absorbed) and D (n,) for the calibration error at the application points.
    ell_mev, kappa: numbers, or dicts group -> value (CalSlices.group); no correlation between groups."""
    ell_of, kap_of = _per_group(ell_mev), _per_group(kappa)
    tm = cs.tm; coef = cs.coef; ws_sorted = sorted(coef); sc = cs.scale
    E_app = np.asarray(E_app, float); w_app = np.asarray(w_app, float); n = len(E_app)
    cols = {}; c0s = {}
    for w in np.unique(w_app):
        E, U = cs.sl[float(w)]; d = int(cs.degree[float(w)])
        if deg_override and float(w) in deg_override: d = deg_override[float(w)]
        tm = lambda x: cs.tmw(x, w)
        Vc = cheb.chebvander(tm(E), d); Vp = np.linalg.pinv(Vc); c0 = abs(float((Vp @ U)[0]))
        ma = np.abs(w_app - w) < 1e-12; Va = cheb.chebvander(tm(E_app[ma]), d); c0s[float(w)] = (ma, c0)
        for a in range(d + 1, cs.last_omitted + 1):
            s = size_floor(coef, ws_sorted, float(w), a, 3 * floor)
            if s is None: continue
            v = np.zeros(n)
            v[ma] = cheb.chebvander(tm(E_app[ma]), a)[:, a] - Va @ (Vp @ cheb.chebvander(tm(E), a)[:, a])
            cols.setdefault(a, []).append((float(w), s * c0 * kap_of(cs.group(w)) / sc, v))
    Gs = []
    for a, lst in cols.items():
        ws = np.array([x[0] for x in lst]); s = np.array([x[1] for x in lst]); V = np.column_stack([x[2] for x in lst])
        gr = np.array([cs.group(w) for w in ws])
        for g in np.unique(gr):                  # no correlation between groups: one factor per group
            m = gr == g; dw = ws[m][:, None] - ws[m][None, :]; ell = ell_of(int(g))
            # ell = 0: independent trap frequencies (as in cross_omega_fit)
            corr = (np.abs(dw) < 1e-12).astype(float) if ell == 0 else np.exp(-0.5 * (dw * HB / ell) ** 2)
            K = corr * np.outer(s[m], s[m])
            ev, Q = np.linalg.eigh(K); k = ev > ev.max() * 1e-14
            Gs.append(V[:, m] @ (Q[:, k] * np.sqrt(ev[k])))
    G = np.hstack(Gs) if Gs else np.zeros((n, 0))
    D = np.zeros(n)
    for w, (ma, c0) in c0s.items(): D[ma] = (floor * c0 / sc) ** 2
    return G, D


def _loglik(M, y):
    M = 0.5 * (M + M.T); dd = np.sqrt(np.diag(M)); Mn = M / np.outer(dd, dd); yn = y / dd
    ev, Q = np.linalg.eigh(Mn); ev = np.maximum(ev, EVREL)
    z = (Q.T @ yn) / np.sqrt(ev)
    return float(-0.5 * (z @ z) - 0.5 * np.log(ev).sum() - np.log(dd).sum())


def cross_omega_fit(cs: CalSlices, floor, a_max=None, ells_mev=ELLS_MEV, kaps=KAPS, group=None):
    """Joint profile likelihood of every slice's residual (in the orthogonal complement of its fitted degree)
    over (ell, kappa); group: only the slices of that group (CalSlices.group), None = all.
    Returns dict(ell_MeV, kappa_ML, logL, dlogL_vs_indep, n_slices, dims), or None when no slice has a residual."""
    coef = cs.coef; ws_sorted = sorted(coef); tm = cs.tm
    if a_max is None:
        a_max = cs.last_omitted
    blocks = []
    for w in sorted(cs.sl):
        if group is not None and cs.group(w) != group: continue
        E, U = cs.sl[w]; n = len(E); d = int(cs.degree[w])
        if n - d - 1 <= 0: continue
        t = cs.tmw(E, w); V = cheb.chebvander(t, d)
        Qf, _ = np.linalg.qr(V, mode="complete"); Q = Qf[:, d + 1:]
        c0 = abs((np.linalg.pinv(V) @ U)[0]); y = Q.T @ U
        cols = {}
        for a in range(d + 1, a_max + 1):
            s_a = size_floor(coef, ws_sorted, float(w), a, 3 * floor)
            if s_a is None: continue
            cols[a] = (s_a, Q.T @ cheb.chebvander(t, a)[:, a])
        blocks.append((w, y, c0, cols))
    if not blocks:
        return None
    idx = np.cumsum([0] + [len(b[1]) for b in blocks]); N = idx[-1]
    yall = np.concatenate([b[1] for b in blocks])
    Fl = np.diag(np.concatenate([[(floor * b[2]) ** 2] * len(b[1]) for b in blocks]))

    def Ktr(ell_mev):
        K = np.zeros((N, N))
        for i, (wi, yi, ci, Ci) in enumerate(blocks):
            for j in range(i, len(blocks)):
                wj, yj, cj, Cj = blocks[j]
                k = 1.0 if i == j else (0.0 if ell_mev == 0 else np.exp(-0.5 * ((wi - wj) * HB / ell_mev) ** 2))
                if k < 1e-14: continue
                blk = np.zeros((len(yi), len(yj)))
                for a in set(Ci) & set(Cj):
                    blk += Ci[a][0] * Cj[a][0] * np.outer(Ci[a][1], Cj[a][1])
                blk *= ci * cj * k
                K[idx[i]:idx[i + 1], idx[j]:idx[j + 1]] = blk
                if j != i: K[idx[j]:idx[j + 1], idx[i]:idx[i + 1]] = blk.T
        return K
    sc = blocks[0][2]; yn = yall / sc; Fn = Fl / sc ** 2
    res = {}
    for ell in ells_mev:
        Kn = Ktr(ell) / sc ** 2
        res[ell] = max(((_loglik(k ** 2 * Kn + Fn, yn), k) for k in kaps), key=lambda t: t[0])
    ell_ml = max(res, key=lambda e: res[e][0])
    return dict(ell_MeV=float(ell_ml), kappa_ML=float(res[ell_ml][1]),
                at_kappa_limit=bool(res[ell_ml][1] == max(kaps)), logL=float(res[ell_ml][0]),
                dlogL_vs_indep=float(res[ell_ml][0] - res[0.0][0]), n_slices=len(blocks), dims=int(N))


def cross_omega_fit_groups(cs: CalSlices, floor, **kw):
    """{group: cross_omega_fit of that group}.  A group without any slice residual borrows the other group's result
    (marked borrowed=True); None when no slice of any group has a residual."""
    out = {g: cross_omega_fit(cs, floor, group=g, **kw) for g in cs.groups}
    have = [g for g in out if out[g] is not None]
    if not have:
        return None
    for g in out:
        if out[g] is None:
            out[g] = dict(out[have[0]], borrowed=True)
    return out
