"""The building blocks of the regularized fit: whitening, the ridge solver, the grid search, the jackknife, and the
cross-validation diagnostic."""
import numpy as np
import pytest

from tcf_berw.protocol import fit as PF


def _toy(n_sl=7, per=10, seed=0, scale=1.0):
    """A small problem with a geometric expansion, a rank-2 correlated error and a white floor."""
    rng = np.random.default_rng(seed); tE = np.tile(np.linspace(-0.95, 0.95, per), n_sl)
    om = np.repeat(np.linspace(0.01, 0.05, n_sl), per); q = om ** 2 / np.max(om ** 2)
    terms, F = PF.lattice(tE, q, 8, 3)
    c = np.array([0.4 ** a * 0.3 ** b for a, b in terms]) * rng.normal(size=len(terms))
    G = 1e-7 * rng.normal(size=(len(tE), 2)); D0 = np.full(len(tE), 1e-18)
    R = F @ c + G @ rng.normal(size=2) + 1e-9 * rng.normal(size=len(tE))
    return terms, F * 1.0, R * scale, G * scale, D0 * scale ** 2, om


def _small_grid():
    return PF.Grid(J=(1e-10, 1e-9), lA=(-2, 0, 2, 4), r=(0.1, 0.3, 0.6), rho=(0.1, 0.3, 1.0))


def test_whitener_matches_explicit():
    terms, F, R, G, D0, om = _toy(); D = PF.white(D0, R, 1e-10)
    Dh = 1 / np.sqrt(D); top = np.vstack([Dh[:, None] * G, np.eye(G.shape[1])])
    Q, _ = np.linalg.qr(top, mode="complete"); W = Q[:, G.shape[1]:][:len(R)].T * Dh[None, :]
    w = PF.Whitener(G, D)
    assert np.allclose(w(F), W @ F, rtol=0, atol=1e-13 * np.abs(W @ F).max())
    assert np.allclose(w(R), W @ R, rtol=0, atol=1e-13 * np.abs(W @ R).max())


def test_ridge_matches_normal_equations():
    """On a well-conditioned case the refined QR/SVD solution equals the textbook ridge solution."""
    terms, F, R, G, D0, om = _toy(); D = PF.white(D0, R, 1e-9); w = PF.Whitener(G, D); X = w(F); y = w(R)
    reg = np.array([t not in PF.SEED for t in terms]); sd = PF.prior_sd(terms, 1.0, 0.5, 0.5)
    c, P = PF.ridge(w, X, F, R, reg, sd)
    L = np.diag(np.where(reg, 1 / sd, 0.0) ** 2)
    c_ne = np.linalg.solve(X.T @ X + L, X.T @ y)
    assert np.allclose(c, c_ne, rtol=1e-8, atol=1e-10 * np.abs(c_ne).max())
    assert np.allclose(P @ P.T, np.linalg.inv(X.T @ X + L), rtol=1e-6, atol=1e-12)


def test_grid_neighbours_and_edges():
    g = PF.Grid()
    assert g.dims == (len(PF.J_GRID), len(PF.LA_STEPS), len(PF.R_GRID), len(PF.RHO_GRID))
    assert len(g.neighbours((1, 5, 5, 5))) == 81 and len(g.neighbours((0, 0, 0, 0))) == 16
    e = g.on_edge((0, 0, 0, 0)); assert not e["J"] and e["A"] and e["r"] and e["rho"]      # J = 0 is the natural end
    assert g.on_edge((len(PF.J_GRID) - 1, 5, 5, 5))["J"] and not any(g.on_edge((1, 5, 5, 5)).values())


def test_search_is_the_grid_minimum():
    terms, F, R, G, D0, om = _toy(); g = _small_grid()
    ctx = PF.Context(G, D0, F, R, om, terms, g); k = PF.search(ctx)
    assert len(ctx.cache) == int(np.prod(g.dims)) and ctx.loss(k) == min(ctx.cache.values())


def test_triangular_and_svd_paths_agree():
    """The well-conditioned shortcut (triangular solve) gives the truncated-SVD solution to rounding."""
    terms, F, R, G, D0, om = _toy(); D = PF.white(D0, R, 1e-10); w = PF.Whitener(G, D); X = w(F)
    reg = np.array([t not in PF.SEED for t in terms]); sd = PF.prior_sd(terms, 1.0, 0.4, 0.3)
    c1, P1 = PF.ridge(w, X, F, R, reg, sd)
    old = PF.COND_TRI; PF.COND_TRI = 1.0                 # every factor counts as ill conditioned
    try:
        c2, P2 = PF.ridge(w, X, F, R, reg, sd)
    finally:
        PF.COND_TRI = old
    assert np.allclose(c1, c2, rtol=1e-10, atol=1e-12 * np.abs(c1).max())
    assert np.allclose(P1 @ P1.T, P2 @ P2.T, rtol=1e-8, atol=1e-14)


def test_selection_scale_equivariant():
    """A common rescaling of the response and its errors (a change of units) leaves the choice unchanged and scales K."""
    t = _toy(); a = PF.select_and_jackknife(t[3], t[4], t[1], t[2], t[5], t[0], _small_grid())
    t = _toy(scale=2.3); b = PF.select_and_jackknife(t[3], t[4], t[1], t[2], t[5], t[0], _small_grid())
    assert a.key == b.key and a.rep_keys == b.rep_keys
    assert np.allclose(b.c, 2.3 * a.c, rtol=1e-9, atol=1e-12 * np.abs(b.c).max())
    assert np.allclose(b.rep_c, 2.3 * a.rep_c, rtol=1e-8, atol=1e-11 * np.abs(b.rep_c).max())


def test_jackknife_replicates_one_per_trap_frequency():
    terms, F, R, G, D0, om = _toy(); s = PF.select_and_jackknife(G, D0, F, R, om, terms, _small_grid())
    assert s.rep_c.shape == (len(np.unique(om)), len(terms)) and len(s.rep_keys) == len(np.unique(om))
    assert all(tuple(k) in s.grid.neighbours(s.key) for k in s.rep_keys)


def test_cv_diagnostic_requires_full_fit():
    import tcf_berw as tb

    class Quick:
        selection = None
    with pytest.raises(ValueError, match="quick fit"):
        tb.cv_table(Quick())


def test_nuisance_independent_frequencies():
    """ell = 0 (independent trap frequencies, chosen by cross_omega_fit for few slices) gives a finite nuisance."""
    import os
    import numpy as np
    import tcf_berw as tb
    from tcf_berw.protocol import calerr as CE
    from conftest import DATA
    d = np.load(os.path.join(DATA, "calibration", "L0_Z0_R1.0.npz"))
    s = tb.System(L=0, M_R=4.758193725444)
    w = np.unique(d["omega"])[:4]; m = np.isin(d["omega"], w)
    cal = tb.calibrate(s, w, data=tb.CalibrationData(E=d["E"][m], omega=d["omega"][m], U0=d["U0"][m], K_exact=d["K_exact"][m]))
    cs = cal.slices; E = np.concatenate([cs.sl[x][0][1:4] for x in sorted(cs.sl)]); om = np.repeat(sorted(cs.sl), 3)
    for ell in (0.0, 1.0):
        G, D = CE.nuisance(cs, E, om, ell, 1.0, 1e-9)
        assert np.all(np.isfinite(G)) and np.all(np.isfinite(D))


def test_ridge_with_fewer_rows_than_terms():
    """Very few levels (a cross-validation fold of a small jackknife sample): the augmented system has fewer rows than
    terms; the truncated SVD gives a finite minimum-norm solution instead of an index error."""
    import numpy as np
    from tcf_berw.protocol import fit as PF
    terms, _ = PF.lattice(np.zeros(1), np.zeros(1))
    reg = np.array([t not in PF.SEED for t in terms]); p = len(terms)
    rng = np.random.default_rng(0); X = rng.normal(size=(3, p))
    c, P = PF.ridge(lambda z: z, X, X, rng.normal(size=3), reg, np.ones(p))
    assert c.shape == (p,) and np.all(np.isfinite(c)) and np.all(np.isfinite(P))


def test_full_fit_with_four_trap_frequencies_completes_with_alert():
    """With fewer than MIN_SLICES_FULL trap frequencies the full fit completes, warns and alerts (band unreliable)."""
    import os
    import numpy as np
    import pytest
    import tcf_berw as tb
    from tcf_berw.extract import MIN_SLICES_FULL
    from conftest import DATA
    lv = tb.read_levels(os.path.join(DATA, "levels", "ws_Z0_L0.csv"))
    w = np.unique(lv["omega_MeV"])[:MIN_SLICES_FULL - 1]; m = np.isin(lv["omega_MeV"], w)
    lv = {k: np.asarray(v)[m] for k, v in lv.items()}
    s = tb.System(L=0, M_R=4.758193725444)
    p = tb.prepare(lv, s, method="calibration-free")
    with pytest.warns(tb.TCFBERWWarning, match="order='auto'"):
        res = tb.solve(p)
    assert np.all(np.isfinite(res.K_probe)) and any("not reliable" in a for a in res.hyper["alerts"])
    assert np.all(np.isfinite(tb.quick_solve(p, "auto").K_probe))
