# Numerical methods and their settings

The Supplemental Material of the paper (Secs. S4 and S5) describes the numerical methods; this file gives the
settings behind them, so that readers can reproduce the calculations.  Natural units ($\hbar = c = 1$, fm$^{-1}$)
inside the code, MeV at the interface.  Everything runs in double precision except where arbitrary precision is stated.

In the equations below, $\ell$ is the orbital angular momentum (`System.L`)
and $\mu$ is the reduced mass (`System.M_R` in $\mathrm{fm}^{-1}$).
The Python property `System.mu` denotes the [highest subtracted Taylor degree](PROCEDURE.md#2-background-pole-sum).

## Trapped levels (`tcf_berw.core.trapped`, `tcf_berw.core.lagrange_mesh`)

- Lagrange--Legendre mesh of $[0, a]$ regularized at the origin, basis $\hat f_j(x) \propto (x/x_j) P_N(2x-1)/(x-x_j)$,
  $x = r/a$ (Baye, Phys. Rep. 565 (2015) 1).  Kinetic energy plus Bloch operator exact in this basis; a local
  potential is diagonal; a nonlocal kernel enters as $\sqrt{a\lambda_i}\,V_\ell(r_i,r_j)\sqrt{a\lambda_j}$; the
  separable calibration as $\lambda (g_i\sqrt{a\lambda_i})(g_j\sqrt{a\lambda_j})$.
- Diagonalization: LAPACK `eigh`.
- Box: starts at the classical turning point of the highest requested oscillator state plus six oscillator lengths
  $b = (\mu\omega)^{-1/2}$ and grows by $4b$.
- Mesh: at each box the number of points starts at $\max(100, 1.3n + 50)$ for $n$ requested states and grows in steps
  of 50, later 200, up to 4000.
- Acceptance: the levels below the cap change by less than the requested relative precision (default $10^{-10}$;
  $10^{-12}$ for the application levels of the paper) both between successive meshes and between successive boxes;
  mesh exhaustion raises an error and box exhaustion produces a warning.

## Background poles and residues (`tcf_berw.core.poles`, `tcf_berw.background`)

- Neutral: closed form of the oscillator, $E_n = (2n + \ell + 3/2)\omega$, $n = 0..150$.
- Charged: the 151 lowest levels of trap plus point Coulomb from the Lagrange mesh, converged in mesh and box as above.
  Energies and residues below 150 MeV are refined by shooting (Dormand--Prince 8(5,3)): the solution regular at the
  origin, integrated outward, and the one decaying at large $r$, integrated inward from the classically forbidden
  region, are matched at the outer classical turning point; the energy is the zero of their Wronskian; the residue
  follows from the normalization integral and $u(r)/r^{\ell+1}$ at the origin.  This avoids the $\sim 10^{-8}$
  accuracy limit of mesh eigenvectors.
- Check the [shipped pole sets](USER_GUIDE.md#shipped-pole-sets) before
  computing new charged poles. Additional sets are [cached on disk](USER_GUIDE.md#caches).
- Truncation at 151 poles: `reproduce_paper/pole_truncation.py` (Supplemental Material, Sec. S1).

## Calibration (`tcf_berw.calibration`, `tcf_berw.core.separable_green`, `tcf_berw.core.separable_free_K`)

- With `solver="auto"`, the package uses the Lagrange mesh at $R\ge 0.5$ fm and
  the trapped Green function below 0.5 fm. To check convergence at fixed $R$
  and $\lambda$, set `solver="mesh"` or `solver="green"` in `SeparableCalibration`.
  The cache distinguishes the two methods. An automatic choice and its explicit
  equivalent share the same cached results.
- The mesh solver requests at least 25 positive levels per frequency and checks
  convergence in mesh size and radial extent. It requests more levels when
  needed to reach $1.1\,E_{\rm cap}$. The mesh and Green-function solvers retain
  levels below $\max(120\ {\rm MeV},1.1 E_{\rm cap})$ and $1.1 E_{\rm cap}$,
  respectively. Compare levels in the common window, including any upper
  interpolation point.
- The Green-function solver finds roots of the separable quantization condition
  between consecutive background levels (Supplement Sec. S2).
  The solver multiplies the secular equation by the background Wronskian
  before bracketing roots. The resulting continuous function has alternating
  signs at consecutive poles for nonzero overlaps. A failed interlacing
  check stops the calculation. Attraction also admits a root below the
  first pole, possibly below threshold.
- For each calculated level, let $d$ be the distance to the closest pole
  and $S=\max(|E|,|E_{\rm pole}|,\omega)$. The resolution test compares
  $d/S$ with the nominal solver tolerance $t$ ($10^{-10}$ on the mesh,
  $10^{-13}$ for the Green function). For a charged pole above the shooting
  cutoff the test uses at least the pole mesh tolerance. A gap at or below
  this resolution raises an error. A gap below $\sqrt{t}$ in scaled units
  triggers a warning because an energy change of $tS$ would cost more than
  half the nominal decimal precision in the gap. This is a sensitivity
  diagnostic. The tolerance is neither a certified error bound nor a measure
  of the final scattering uncertainty.
- For the in-window levels and the first point above the window, the solver also
  evaluates $U_0$ at the adjacent floating-point energies on both sides.
  A warning reports the largest change if it exceeds $\sqrt{\epsilon}$
  times $|\mathcal K_{\rm cal}-U_0|$, where $\epsilon$ is machine precision.
  This probes cancellation at fixed $\mathcal K_{\rm cal}$. A relative change
  can be large near a zero of the correction, so the message also gives the
  absolute change. The test does not bound errors in the input energies.
- The separable reference uses nested Gauss–Legendre integration and Chebyshev
  interpolation of $gF_\ell$ and $gG_\ell$. Each energy has its own convergence
  check. Write $s=r_{\max}/R$ and let $Q$ be the regularized upper incomplete
  gamma function. The initial $s$ satisfies $Q(\ell+3/2,s^2)=\epsilon^2$, where
  $\epsilon$ is double-precision machine epsilon. This bounds the relative
  norm of the omitted form factor. For negative energies add $\kappa R$ to
  allow for the growth of the regular solution.
- Start with $n=\max(80,32+\lceil |k|R(s+1)\rceil)$ nodes for each radial
  integral and the Chebyshev interpolation. Set $m=\lceil 1.25n\rceil$.
  Compare $K(s+1,m)$ separately with $K(s,m)$ and $K(s+1,n)$. Each difference
  must be at most $10^{-11}\max(|K(s+1,m)|,R^{-(2\ell+1)})$. Increase the failed
  parameter and repeat, with at most five attempts and 400 nodes per dimension.
  The solver returns the value on the larger, finer grid.
- The neutral Gaussian has an analytic limit at threshold and a closed form
  for positive energies. If oscillatory cancellation prevents convergence,
  the solver checks the positive-energy expression at 40 and 65 decimal
  digits. An unresolved calculation raises `ArithmeticError`. The charged
  reference at zero uses the regular and decaying modified Bessel solutions.
  See [below-threshold continuation](BELOW_THRESHOLD_CHARGED_ERE.md).
- The supplied calibration tables use adaptive radial integration. The cache
  key includes the numerical prescription, background settings and Coulomb backend.

To inspect a calculation with an existing `system` in natural units, use

```python
from tcf_berw.calibration import SeparableCalibration, free_K_separable
values, checks = free_K_separable(
    system, SeparableCalibration(), [10 / 197.3269804], return_diagnostics=True
)
print(checks[0])
```

The diagnostic changes are scaled numerical differences. They do not estimate
the uncertainty of the extracted scattering observable. A systematic reference
error shared by all trap frequencies can persist in every jackknife replicate.

### Short calibration ranges (why R = 1 fm)

The calibration's own trap contamination scales as $R^{3-2\ell}$, so in the $s$ and $p$ waves it could be removed by
$R \to 0$, with the strength retuned at each $R$ to keep the calibration's scattering in the window.  This requires
increasingly fine tuning: $\mathcal{K}_{\rm cal} = N(E)\,[1/\lambda - {\rm PV}\langle g|G_0|g\rangle]$ becomes the
difference of two terms that grow as $R^{-(2\ell+1)}$ relative to their result, and numerical errors of the
calibration are amplified by the same factor.  With the strength tuned so that $\mathcal{K}_{\rm cal}(10\,{\rm MeV})$
equals that of the finite-range calibration, the amplification $|d\mathcal{K}_{\rm cal}/d\ln\lambda|$ is 285,
$2.3\times10^3$ and $1.8\times10^4$ at $R$ = 0.1, 0.05 and 0.025 fm in the $p$ wave, compared with 4, 10 and 21 in the
$s$ wave.  The [range study](../reproduce_paper/results/calibration_range.json)
compares the resulting errors at 10, 20 and 30 MeV for the neutral Woods–Saxon
P wave. Each table uses one tuned strength across frequencies at fixed $R$.
In the small-range limit, one can instead vary the strength to place individual
calibration levels between poles. The calibration contamination vanishes in this
limit for S and P waves. At finite $R$, the contamination can depend on the
strength, and for $\ell\geq2$ the scaling gives no vanishing limit. The standard
fit uses a single calibration interaction. See the footnote in Supplemental Sec. S2.

## Coulomb functions (`tcf_berw.core.coulomb_funcs`, `tcf_berw.core.coulomb_backend`)

$F_\ell$, $G_\ell$ and their derivatives from the arbitrary-precision functions of `mpmath` (derivatives by numerical
differentiation), which produced all results of the paper.  A compiled version of Barnett's continued-fraction routine
COULFG, which agrees with them to $10^{-15}$ in the range of $\eta$ and $kr$ used, is used instead if it is installed;
it is not part of the package.  Rescaled forms that stay finite near threshold are used for the Coulomb-modified
$\mathcal{K}$; $h(\eta)$ through the digamma function.

## Extraction (`tcf_berw.protocol`)

- To eliminate the correlated calibration error $G\xi$ with $\xi\sim\mathcal N(0,I)$,
  let $D$ be the diagonal matrix of uncorrelated variances. Stack $D^{-1/2}G$
  above an identity matrix $I$ with one row per column of $G$. QR factorization
  of this stack gives the orthogonal complement used to whiten the data and
  design matrix. `fit.Whitener` stores Householder reflectors and applies them
  with LAPACK `dormqr`.
- Each coefficient with a Gaussian prior contributes a row $c_{ab}/\sigma_{ab}$
  to the least-squares problem. The five seed terms have no prior. `fit.ridge`
  scales the augmented columns to unit norm and factorizes the matrix by QR.
  For a square triangular factor with an estimated condition number below
  $10^8$ (LAPACK `dtrcon`), the solver uses direct substitution. Otherwise it
  uses an SVD (`gesdd`, with `gesvd` as a fallback), retaining singular values
  above $10^{-13}$ times the largest.
- After the initial solve, one step of iterative refinement uses the residual
  formed before whitening. Both solves use double precision. In all 40 benchmarks,
  rescaling the response and its uncertainties by 2.3 or by $1+10^{-12}$ left
  the selected grid point unchanged. After undoing the rescaling, the largest
  relative change in $\mathcal K$ was at most $2\times10^{-13}$.
- Cross-validation (`fit.Context.loss`) and its grid search (`fit.search`), and the jackknife samples
  (`fit.replicate`), run in parallel processes with one BLAS thread each (`n_jobs`); the result does not depend on
  `n_jobs`.

## Exact references and test data (`tcf_berw.solvers`, not used by the extraction)

- Radial equations integrated with Dormand--Prince 8(5,3), relative tolerance $3\times10^{-14}$ (local) and
  $10^{-12}$ (nonlocal); $\tan\delta$ from the integral identity of Supplement Sec. S4.
- Local: the regular solution $f = cF$ of the reference problem and the running integral
  $2\mu\int_0^r f\,V_{\rm sr}u$ are integrated together from their Frobenius series
  $r^{\ell+1}(1 + \mu\alpha r/(\ell+1) + \dots)$ (linear term for point Coulomb only); $c$ from the Wronskian of $f$
  with $G$ at $a$.  The matching radius $a$ is where $|V(r)|\,r^{2\ell+2}$ has fallen below $10^{-16}$ of its maximum.
- Nonlocal: Nyström discretization on Gauss--Legendre panels of 0.5--1 fm with 12 nodes each,
  $(Vu)(r) \simeq \sum_j V_\ell(r, r_j)c_j$, $c_j = w_j u(r_j)$; $u = u_0 + \sum_j c_j v_j$ with
  $v_j'' - q v_j = 2\mu V_\ell(r, r_j)$, $v_j(0) = 0$, all integrated in one pass, the $c_j$ fixed by the collocation
  conditions at the nodes.
- Tabulated potentials: tables on the Gauss--Legendre nodes of $[0, r_{\max}]$ are interpolated by the polynomial
  through the nodes (barycentric form).  A nonlocal table that vanishes at the origin is first divided by
  $s(r)s(r')$, $s = r/(r + 1\,{\rm fm})$, so that the interpolant vanishes there exactly without amplifying rounding
  noise at large $r$.  Tables on other grids use quintic splines.  For a Woods--Saxon or Perey--Buck table on
  $[0, 20]$ fm with 100--160 nodes the levels agree with those of the analytic interaction to $\lesssim 2\times10^{-12}$
  where the level solver converges that far, and $\mathcal{K}$ to $\lesssim 5\times10^{-12}$ (local) and
  $\lesssim 10^{-12}$ (nonlocal, $N = 120$).
- Kernels act on $u(r) = rR(r)$; kernels that vanish at the origin and kernels that stay finite there are both
  reproduced to this accuracy.
- Coulomb: added from $Z_1Z_2$ as the field of a Gaussian charge, as point Coulomb, or as any function $V_C(r)$ that
  reaches $Z_1Z_2\alpha_{\rm EM}/r$ at large $r$ (checked).  A uniformly charged sphere is not provided and not
  recommended: the jump of its second derivative at $R_c$ makes the trapped levels converge only as $N^{-3}$ in the
  mesh size, to about $2\times10^{-8}$ at the largest mesh ($N = 4000$, $\omega \approx 1$ MeV), and the
  nonlocal reference $\mathcal{K}$ from fixed panels uncertain at $10^{-7}$.  A Gaussian charge of the same rms radius
  converges to $10^{-10}$.  The Coulomb term is never folded into a tabulated potential.

## Computing time

The neutral timing study ran on an Intel Core Ultra 7 165U laptop under WSL
with five worker processes and one BLAS thread per worker. Each run began
with an empty cache. Times are wall-clock seconds. Preparation of the calibration is listed
separately from the full fit, which includes cross-validation and jackknife
reselection.

| System | Levels | Frequencies | Calibration-free fit | Calibration | Calibrated fit |
|---|---:|---:|---:|---:|---:|
| Woods–Saxon S wave | 335 | 77 | 136.4 | 9.6 | 110.6 |
| Gaussian D wave | 162 | 20 | 41.7 | 3.2 | 47.6 |
| Perey–Buck G wave | 110 | 11 | 30.9 | 2.0 | 33.7 |

Each timing is a single run. Both methods use the same levels within each row.
The timing script sets `cal_min_levels=1` for calibrated runs to keep the
same levels in both methods. The default of L + 3 used in the main paper
comparisons changes the Woods–Saxon sample. See the [script](../reproduce_paper/berw_timing.py) and
[measurements](../reproduce_paper/results/berw_timing.json).

## Checking numerical convergence

### New interactions

The adaptive checks above apply to the separable free-space reference.
Other calculations have independent limits.

- For the trapped Green function, the source interval ends at nine form-factor ranges. The inward
  solution starts twelve oscillator lengths beyond the larger of that
  endpoint and the classical turning point. Compare with a larger interval
  if a calibration level is unusually close to a pole.
- Without a tolerance, the local solver searches weighted tails out to 80 fm and warns when a
  tail remains significant. For a user-supplied table, verify convergence
  by increasing both its extent and its sampling density.
- The standard Perey–Buck reference uses 20 fm and 1 fm panels with 12
  nodes each. For custom ranges, compare larger domains and smaller panels
  separately using `free_K(..., tol=1e-9)`. Increasing
  the domain alone cannot resolve a narrow kernel. A general nonlocal
  interaction supplies its own radial extent and uses 0.5 fm panels.
- Use `truncation_scan` for the extraction orders. Inspect search-boundary
  alerts and the actual calibration coverage before interpreting a band.

### Background and calibration

The calibration and application use the same subtracted sum. Increasing the
energy window or decreasing the trap frequency can bring the last retained
pole closer to the data. Mesh convergence of an individual pole does not
test the length of the sum.

Every calibration-based fit records `result.hyper["pole_check"]`. Let
$H_\omega$ be the least-squares map from the calibration values to an
application level at fixed polynomial degree. The check removes the upper
quarter of the poles (151 to 113 at the defaults) and evaluates the change
$\Delta U_0(E)-H_\omega\Delta U_0(E_{\rm cal})$. It warns if this exceeds
the pointwise calibration standard deviation, if a shortened sum does not
span the sampled energies, or if charged data including the guard extend
beyond the shooting limit. The first comparison uses the diagonal of the
calibration covariance including the floor. It omits the fitted white noise.
A warning identifies a sensitivity in the input to the extraction. Its size
does not directly predict a change in the phase shift.

For an end-to-end test with more poles, rerun the fit with the same levels,
interaction, and window. This also repeats degree selection and the jackknife.

```python
from dataclasses import replace

options = dict(method="calibration-based", cal_min_levels="L+3")
first = tb.fit(levels, system, **options)
larger = replace(system, pole_count=301)
second = tb.fit(levels, larger, **options)
print(first.hyper["pole_check"])
print(first.K_probe, first.band_probe)
print(second.K_probe, second.band_probe)
```

For a charged system, independently increase `shoot_max_MeV` above the
sampled range and repeat. Above the default 150 MeV the pole solver retains
mesh values without shooting refinement. Changing either setting can require
expensive new pole calculations. The cache distinguishes these settings.
Generate a new calibration after changing the pole settings. For a saved
ordinary table the package checks the supplied `U0` on retained slices even
when the requested pole count is 151. For an older table without metadata,
specify the original interaction and verify the physical system before reuse.
A refined table stores the difference formed before rounding. Replacing only
`U0` would leave this difference unchanged. Regenerate refined tables that
lack system or interaction settings. See [saving calibration data](USER_GUIDE.md#saving-and-reusing-calibration-data).

After nominally identical trap frequencies are merged, the calibration
cache and the in-memory neutral background cache preserve the exact
frequency. This prevents reuse of a spectrum from a nearby frequency in
another run. Existing charged pole files retain their original keys at
the default settings.

### Free-space comparison

```python
K, info = tb.solvers.free_K(interaction, system, [10., 20., 30.],
                            tol=1e-9, return_info=True)
print(info)
```

With a tolerance, the local solver extends the search for the nuclear and
finite-charge tails and compares two matching radii. For Perey–Buck the
solver tests a larger domain at fixed fine panel width and a smaller panel
width on the enlarged domain. The smallest nonlocality length requires the
finest resolution near $r=r'$. A general `Nonlocal` kernel has the support
declared by its author. Only the panel width is refined in that case.
Extending a tabulation requires additional input. Resolution below the
original table spacing must be established separately.

The test uses the maximum change over energies divided pointwise by the
larger magnitude of the two K values. Near a zero of K, a relative target
may be unattainable. The default limits are five refinement steps and
2,048 nonlocal quadrature nodes. Unresolved refinements raise
`ArithmeticError`. Memory grows quadratically with node count.
Omit `tol` for the standard local and nonlocal benchmark settings.
The separable calibration reference always tests convergence, using
its own range-scaled metric. The 9R source interval for the trapped
short-range Green function is a separate calculation of calibration levels.
A convergence test for the reference does not certify the error of a
phase extracted from the levels.

If the positive-energy charged separable quadrature fails to settle, the
solver computes the Chebyshev coefficients of the two radial products by
a cosine transform. It integrates their polynomial representation directly
and checks both the radius and the order again. Acceptance also requires
agreement with at least one of the triangular quadratures at the specified
tolerance. The diagnostic method is `charged-series`.
