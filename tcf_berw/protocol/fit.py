"""Regularized least squares, cross-validation and jackknife uncertainty.

Model.  The application response R_i = (U0 + U_cal)(E_i, omega_i) / s is expanded on the basis functions
T_a(t_E) q^b, a <= LAT_A, b <= LAT_B (q ~ omega^2, scaled to O(1)).  The b = 0 columns are the free-space K, the
b >= 1 columns the trap contamination.  The calibration error is a correlated nuisance G xi (xi ~ N(0, I)) plus a
white diagonal D = D0 + (J median|R|)^2; it is eliminated exactly by generalized least squares (whitening).

Regularized least squares (ridge, Tikhonov).  The five seed terms SEED are unregularized; every other coefficient has
a Gaussian prior c_ab ~ N(0, sigma_ab^2) with sigma_ab = A r^a rho^b.  Every term up to the truncation orders stays in the fit; there is no
term selection.  The normal equations are never formed: QR of the column-scaled augmented matrix, SVD of its small
triangular factor truncated at RCOND (stable when the system is nearly singular), and REFINE_STEPS correction solves (initial fit followed by refinement) with the residual R - F c formed before whitening.  Double precision throughout.

Choice of (J, A, r, rho).  Leave-one-trap-frequency-out cross-validation on a fixed grid (J_GRID x LA_STEPS x R_GRID x
RHO_GRID; A relative to the size of the seed coefficients): for each of up to MAX_HELD held-out trap frequencies,
spread evenly over the data, the rest is fitted and the held-out levels are predicted.  The loss is the sum of the
held-out residuals whitened by the calibration-error covariance G G^T + D0, which does not contain J, so that losses at
different J are comparable.  Each fold uses its training levels only: the noise scale J median|R| and the seed
amplitude A_seed are recomputed from them.  The whole grid is evaluated: the loss has several separated local minima (a
coarse-to-fine descent found the global minimum in only 12 of the 40 paper systems).

Uncertainty.  Delete-one-trap-frequency jackknife over all trap frequencies, with local reselection: in each replicate one
trap frequency is removed and the choice is redone within the grid neighbourhood (one step in each of J, A, r, rho) of
the full-data choice, with the same cross-validation on the remaining trap frequencies.  The band is the jackknife
spread sqrt((n-1)/n sum (K_i - mean)^2) of K over the n replicates.

Ingredients: ridge regression (Hoerl & Kennard 1970; Hansen 1998); grouped cross-validation for the choice of
regularization (Stone 1974; Golub, Heath & Wahba 1979); delete-one-group jackknife (Efron & Stein 1981; Shao & Tu
1995) applied to the procedure including its choices (Efron 2014); iterative refinement (Bjorck 1967).
"""
from __future__ import annotations

import dataclasses as dc
import itertools

import numpy as np
from scipy.linalg import lapack, qr as _qr, solve_triangular, svd as _svd

from ..core.chebyshev import _cheb_T

LAT_A, LAT_B = 15, 6                                   # default truncation orders a <= 15, b <= 6
SEED = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1)]       # unregularized terms
J_GRID = (0.0, 1e-12, 1e-11, 1e-10, 1e-9)              # noise level, relative to median |R| (0: calibration error alone)
LA_STEPS = (-6, -4, -2, 0, 2, 4, 6, 8, 12, 16, 20)     # log10 of A / A_seed
R_GRID = (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7)
RHO_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0)
MAX_HELD = 12
RCOND = 1e-13
COND_TRI = 1e8                                         # below this estimated condition number: triangular solve, no SVD
REFINE_STEPS = 2
SAME = 1e-12                                           # trap frequencies equal to this relative tolerance are one


def max_determinable_trap_order(n_slices):
    """Highest trap power b that n_slices distinct trap frequencies determine (b = 0..n_slices-1)."""
    return max(0, int(n_slices) - 1)


# ----------------------------------------------------------------------------------------------- design
def lattice(tE, q, lat_a=LAT_A, lat_b=LAT_B):
    """All terms T_a(t_E) q^b, a <= lat_a, b <= lat_b, at the levels (tE, q arrays).  Returns (terms, F): the (a, b)
    list sorted by b then a, and the design matrix with one column per term."""
    cols = {(a, b): _cheb_T(a, tE) * q ** b for b in range(lat_b + 1) for a in range(lat_a + 1)}
    terms = sorted(cols, key=lambda t: (t[1], t[0]))
    return terms, np.column_stack([cols[t] for t in terms])


def probe_rows(terms, tp):
    """Rows of the free-space (b = 0) part of the design at Chebyshev variables tp; zeros in the trap columns."""
    return np.array([[_cheb_T(t[0], np.array([x]))[0] if t[1] == 0 else 0.0 for t in terms] for x in tp])


def prior_sd(terms, A, r, rho):
    """Prior width sigma_ab = A r^a rho^b of every term."""
    a = np.array([t[0] for t in terms], float); b = np.array([t[1] for t in terms], float)
    return A * r ** a * rho ** b


def white(D0, R, J):
    """Calibration uncorrelated variance plus the noise level (J median|R|)^2."""
    return D0 + (J * float(np.median(np.abs(R)))) ** 2 if J else D0


# ----------------------------------------------------------------------------------------------- whitening
class Whitener:
    """Exact elimination of xi ~ N(0, I) in R = F c + G xi + noise(D): with the QR factorization of
    [D^-1/2 G; I] = Q [T; 0], the whitened data are the last n rows of Q^T [D^-1/2 v; 0].  Q is kept as its r
    Householder reflectors (memory O(n r) instead of O(n^2)).  W(v) applies the map to a vector or matrix."""

    def __init__(self, G, D):
        self.n, self.r = G.shape; self.Dh = 1.0 / np.sqrt(np.asarray(D, float))
        if self.r:
            (self.h, self.tau), _ = _qr(np.vstack([self.Dh[:, None] * G, np.eye(self.r)]), mode="raw")
            self.lwork = int(lapack.dormqr("L", "T", self.h, self.tau, np.zeros((self.n + self.r, 1)), -1)[1][0])

    def __call__(self, V):
        V = np.asarray(V, float); vec = V.ndim == 1
        Z = self.Dh[:, None] * V.reshape(self.n, -1)
        if self.r:
            Z = np.vstack([Z, np.zeros((self.r, Z.shape[1]))])
            Z, _, info = lapack.dormqr("L", "T", self.h, self.tau, Z, max(self.lwork, Z.shape[1] * 64))
            if info != 0: raise np.linalg.LinAlgError(f"dormqr info {info}")
            Z = Z[self.r:]
        return Z[:, 0] if vec else Z


def whiten(G, D, F, R):
    """Whitened design and data (X, y) = (W F, W R) for the noise model G G^T + diag(D)."""
    w = Whitener(G, D)
    return w(F), w(R)


# ----------------------------------------------------------------------------------------------- the ridge fit
class _QuietStdout:
    """Silence file descriptor 1 for the duration (LAPACK's gesdd occasionally fails to converge on a finite matrix
    and prints an internal error message to stdout before the error is raised; the fallback below handles the case)."""

    def __enter__(self):
        import os, sys
        try:
            sys.stdout.flush(); self.saved = os.dup(1); nul = os.open(os.devnull, os.O_WRONLY)
            os.dup2(nul, 1); os.close(nul)
        except (OSError, ValueError, AttributeError):
            self.saved = None
        return self

    def __exit__(self, *a):
        import os
        if self.saved is not None:
            os.dup2(self.saved, 1); os.close(self.saved)
        return False


def _svd_small(T):
    """Thin SVD of the triangular factor: LAPACK gesdd (divide and conquer), gesvd (QR iteration) if gesdd fails."""
    try:
        with _QuietStdout():
            return np.linalg.svd(T, full_matrices=False)
    except np.linalg.LinAlgError:
        return _svd(T, full_matrices=False, lapack_driver="gesvd")


def ridge(w, X, F, R, reg, sd, steps=REFINE_STEPS):
    """Regularized least squares: unregularized columns ~reg, the others c_j ~ N(0, sd_j^2).  w: the Whitener of the
    data (X = w(F)).  Returns the coefficients c (all terms) and a factor P of their posterior covariance (P P^T).
    QR of the column-scaled augmented matrix; where its triangular factor is ill conditioned (estimated condition
    number above COND_TRI), its SVD truncated at RCOND; then `steps` correction solves starting from zero, the residual
    R - F c being formed before whitening."""
    m, p = X.shape; ig = np.where(reg)[0]; ng = len(ig)
    A = np.zeros((m + ng, p)); A[:m] = X; A[m + np.arange(ng), ig] = 1.0 / sd[ig]
    cn = np.linalg.norm(A, axis=0); cn[cn == 0] = 1.0
    Q, T = np.linalg.qr(A / cn)
    # fewer rows than terms (very few levels): T is not square, and the truncated SVD gives the minimum-norm solution
    if T.shape[0] == p and lapack.dtrcon(T, norm="1", uplo="U", diag="N")[0] > 1.0 / COND_TRI:
        # well conditioned: the truncation would remove nothing, so the triangular solve gives the same solution
        solve = lambda b: solve_triangular(T, Q.T @ b) / cn
        Pf = lambda: solve_triangular(T, np.eye(p)) / cn[:, None]
    else:
        U, s, Vt = _svd_small(T)
        ok = s > s[0] * RCOND; s, U, Vt = s[ok], U[:, ok], Vt[ok]
        solve = lambda b: (Vt.T @ ((U.T @ (Q.T @ b)) / s)) / cn
        Pf = lambda: (Vt.T / s) / cn[:, None]
    c = np.zeros(p)
    for _ in range(steps):
        c = c + solve(np.concatenate([w(R - F @ c), -(c[ig] / sd[ig])]))
    return c, Pf()


def seed_amplitude(X, y, seed):
    """Largest |c| of the unregularized least-squares fit on the seed terms alone: the reference of A."""
    Xs = X[:, seed]; cn = np.linalg.norm(Xs, axis=0); cn[cn == 0] = 1.0
    U, s, Vt = np.linalg.svd(Xs / cn, full_matrices=False); ok = s > s[0] * 1e-14
    return float(np.max(np.abs((Vt[ok].T @ ((U[:, ok].T @ y) / s[ok])) / cn)))


def held_slices(ws, max_held=MAX_HELD):
    """The held-out trap frequencies of the cross-validation: all, or max_held spread evenly over the sorted list."""
    ws = np.unique(ws)
    return ws if len(ws) <= max_held else ws[np.linspace(0, len(ws) - 1, max_held).astype(int)]


# ----------------------------------------------------------------------------------------------- cross-validation
@dc.dataclass
class Grid:
    """The hyperparameter grid (defaults: the module constants).  Keys are index tuples (iJ, iA, ir, irho)."""
    J: tuple = J_GRID
    lA: tuple = LA_STEPS
    r: tuple = R_GRID
    rho: tuple = RHO_GRID

    @property
    def dims(self):
        return (len(self.J), len(self.lA), len(self.r), len(self.rho))

    def neighbours(self, k):
        nb = [tuple(np.add(k, e)) for e in itertools.product((-1, 0, 1), repeat=4)]
        return [tuple(int(x) for x in q) for q in nb if all(0 <= q[i] < self.dims[i] for i in range(4))]

    def on_edge(self, k):
        """Which choices sit on an edge of the grid (J = 0, the natural lower end of the noise level, is not an edge)."""
        lowJ = k[0] == 0 and self.J[0] > 0
        return dict(J=lowJ or k[0] == self.dims[0] - 1, A=k[1] in (0, self.dims[1] - 1), r=k[2] in (0, self.dims[2] - 1),
                    rho=k[3] in (0, self.dims[3] - 1))


class Context:
    """One extraction problem with a fixed set of levels (all, or all but one trap frequency): its per-J setups
    (whitened full problem, seed amplitude, cross-validation folds), the cross-validation loss of a grid key, and
    the fit at a key."""

    def __init__(self, G, D0, F, R, om, terms, grid: Grid, keep=None, max_held=MAX_HELD):
        self.G, self.D0, self.F, self.R, self.om, self.terms, self.grid = G, D0, F, R, om, terms, grid
        self.keep = np.ones(len(R), bool) if keep is None else np.asarray(keep, bool)
        self.reg = np.array([t not in SEED for t in terms]); self.seed = [terms.index(t) for t in SEED]
        self.held = held_slices(om[self.keep], max_held); self._setup = {}; self.cache = {}

    def _same(self, w):
        return np.abs(self.om - w) <= SAME * abs(w)

    def setup(self, iJ):
        if iJ not in self._setup:
            k = self.keep; J = self.grid.J[iJ]; D = white(self.D0[k], self.R[k], J)
            Gk = self.G[k]; w = Whitener(Gk[:, np.linalg.norm(Gk, axis=0) > 0], D); X = w(self.F[k])
            A0 = seed_amplitude(X, w(self.R[k]), self.seed)
            folds = []
            for wh in self.held:
                # each fold sees its training levels only: the noise scale J median|R| and the seed amplitude
                # A_seed are recomputed from them, so the held-out levels do not enter the training fit
                h = self._same(wh); m = k & ~h; Gm = self.G[m]
                wm = Whitener(Gm[:, np.linalg.norm(Gm, axis=0) > 0], white(self.D0[m], self.R[m], J)); Xm = wm(self.F[m])
                A0m = seed_amplitude(Xm, wm(self.R[m]), self.seed)
                Lc = np.linalg.cholesky(self.G[h] @ self.G[h].T + np.diag(self.D0[h]))
                folds.append((wm, Xm, m, h, Lc, A0m))
            self._setup[iJ] = (w, X, A0, folds)
        return self._setup[iJ]

    def sd(self, key):
        A0 = self.setup(key[0])[2]; g = self.grid
        return prior_sd(self.terms, A0 * 10.0 ** g.lA[key[1]], g.r[key[2]], g.rho[key[3]])

    def loss(self, key):
        """Leave-one-trap-frequency-out loss at a grid key (J-independent metric G G^T + D0 on the held levels)."""
        if key not in self.cache:
            g = self.grid; tot = 0.0
            for wm, Xm, m, h, Lc, A0m in self.setup(key[0])[3]:
                sd = prior_sd(self.terms, A0m * 10.0 ** g.lA[key[1]], g.r[key[2]], g.rho[key[3]])
                c, _ = ridge(wm, Xm, self.F[m], self.R[m], self.reg, sd)
                z = solve_triangular(Lc, self.R[h] - self.F[h] @ c, lower=True); tot += float(z @ z)
            self.cache[key] = tot
        return self.cache[key]

    def fit(self, key):
        """Coefficients and posterior-covariance factor of the fit to the kept levels at a grid key."""
        w, X = self.setup(key[0])[:2]; k = self.keep
        return ridge(w, X, self.F[k], self.R[k], self.reg, self.sd(key))


# worker-process state (process pools): one Context per worker, built once from the arrays
_CTX = {}


def _init_worker(args):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1); _CTX.clear(); _CTX["args"] = args


def _ctx():
    if "ctx" not in _CTX:
        G, D0, F, R, om, terms, grid = _CTX["args"]; _CTX["ctx"] = Context(G, D0, F, R, om, terms, grid)
    return _CTX["ctx"]


def _loss_task(key):
    return _ctx().loss(key)


def _replicate_task(a):
    i, k0 = a; G, D0, F, R, om, terms, grid = _CTX["args"]
    return replicate(G, D0, F, R, om, terms, grid, np.unique(om)[i], k0)


def _evaluate(ctx, keys, mapper):
    new = [k for k in dict.fromkeys(keys) if k not in ctx.cache]
    if new:
        for k, v in zip(new, mapper(_loss_task, new) if mapper is not map else map(ctx.loss, new)):
            ctx.cache[k] = v
    return [ctx.cache[k] for k in keys]


def search(ctx: Context, mapper=map):
    """The cross-validated grid key: the minimum of the loss over the whole grid (ties: the first key in itertools
    order).  The loss has several separated local minima, so the whole grid is evaluated."""
    keys = list(itertools.product(*(range(n) for n in ctx.grid.dims)))
    v = _evaluate(ctx, keys, mapper)
    return keys[int(np.argmin(v))]


def replicate(G, D0, F, R, om, terms, grid, w_out, k0):
    """One jackknife replicate: trap frequency w_out removed, the key re-chosen within the grid neighbourhood of k0 by
    the cross-validation of the remaining data.  Returns (key, coefficients of the refit)."""
    keep = np.abs(om - w_out) > SAME * abs(w_out)
    ctx = Context(G, D0, F, R, om, terms, grid, keep=keep)
    nb = grid.neighbours(k0); v = [ctx.loss(k) for k in nb]; k = nb[int(np.argmin(v))]
    return k, ctx.fit(k)[0]


@dc.dataclass
class Selection:
    """Outcome of the full fit (Result.selection).
    key       : chosen grid indices (iJ, iA, ir, irho);  J, A, r, rho : their values (A absolute, in units of R);
    A_step    : log10(A / A_seed) on the grid;  loss : its cross-validation loss;  on_edge : which choices sit on a grid
    edge;  grid : the Grid;  evaluated : {key: loss} of every key evaluated in the search;
    c, P      : coefficients of all terms at the choice and the factor of their posterior covariance (P P^T);
    replicates: per trap frequency (sorted) the jackknife replicate's key and coefficients (n_omega, p)."""
    key: tuple
    J: float
    A: float
    A_step: float
    r: float
    rho: float
    loss: float
    on_edge: dict
    grid: Grid
    evaluated: dict
    c: np.ndarray
    P: np.ndarray
    rep_keys: list
    rep_c: np.ndarray

    @property
    def n_reselected(self):
        return int(sum(tuple(k) != tuple(self.key) for k in self.rep_keys))


def select_and_jackknife(G, D0, F, R, om, terms, grid: Grid = None, mapper=map):
    """The full procedure: cross-validated choice, the fit at it, and the jackknife with the choice redone.
    mapper: map, or a process pool's map whose workers were started with _init_worker((G, D0, F, R, om, terms, grid))."""
    grid = Grid() if grid is None else grid
    ctx = Context(G, D0, F, R, om, terms, grid)
    k = search(ctx, mapper)
    c, P = ctx.fit(k)
    ws = np.unique(om)
    if mapper is map:
        reps = [replicate(G, D0, F, R, om, terms, grid, w, k) for w in ws]
    else:
        reps = list(mapper(_replicate_task, [(i, k) for i in range(len(ws))]))
    A0 = ctx.setup(k[0])[2]
    return Selection(key=k, J=grid.J[k[0]], A=A0 * 10.0 ** grid.lA[k[1]], A_step=float(grid.lA[k[1]]), r=grid.r[k[2]],
                     rho=grid.rho[k[3]], loss=ctx.cache[k], on_edge=grid.on_edge(k), grid=grid,
                     evaluated=dict(ctx.cache), c=c, P=P, rep_keys=[r_[0] for r_ in reps],
                     rep_c=np.array([r_[1] for r_ in reps]))
