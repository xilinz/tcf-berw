# Extraction methodology

The extraction separates the free-space effective-range function from the
trap dependence of the interaction. Sections S1–S3 of the Supplemental Material
derive the equations. See [Statistics in plain language](STATISTICS_IN_PLAIN_LANGUAGE.md)
for an introduction to the statistical methods.

For a calibrated spectrum, the quantization condition at each retained level gives

$$
R_i=U_0(E_i,\omega_i)+U_{\rm corr}(E_i,\omega_i)
=\mathcal K(E_i)+\sum_{a\ge0,b\ge1} b^S_{ab} E_i^a \omega_i^{2b}.
$$

The terms with positive powers of the trap frequency describe the trap
contamination. The terms independent of frequency yield the free-space
function. The neutral default evaluates the analytic BERW function directly for $R_i$.

## 1. Inputs and fixed settings

| item | value |
|---|---|
| data | table of (omega_i, E_i) in MeV, one channel (one L, below other thresholds, CM energy removed); at least three retained trap frequencies (merged when equal to 1e-9) |
| system | L, reduced mass mu (M_R = mu c^2 / hbar c), Z1 Z2 |
| fit window | \|E\| <= E_cap = 40 MeV; bound states (E < 0) included when the calibration covers them |
| units | natural units (fm): Q_E = 2 M_R E = k^2 (fm^-2), q proportional to omega^2, response K_raw in fm^-(2L+1) |
| truncation orders | T_a(t_E) q^b with a <= 15, b <= 6 (default; `fit(..., truncation=(a_max, b_max))`) |

Levels on trap frequencies without a calibration slice, or outside the window / calibration coverage, are dropped
with an alert (`Result.hyper["alerts"]`).  Only the bound state closest to threshold is used (between two
adjacent bound states the amplitude changes sign, through a pole of K or another singularity); its levels are found by counting: with n + 1 levels below threshold on the lowest
trap frequency, the n lowest levels of every trap frequency are dropped, whatever their sign, since levels do not
cross and rise with omega (a tighter trap can lift the shallow bound state above threshold).  The default repulsive calibration has no level below
threshold. For a calibration-based fit use `tb.match_calibration(levels, system)` (lambda lowered until the lowest
calibration level reaches the lowest application level on every trap frequency); `fit()` warns before its one-time
costs when bound-state levels meet a non-attractive calibration.  The energy interval of the expansion is
[min(0, lowest level used), E_cap].

## 2. Background U0

U0 is the subtracted pole sum of the trap + point-Coulomb Hamiltonian H = T + mu omega^2 r^2 / 2 + Z1 Z2 alpha / r,

    U0(E; omega) = - sum_{i=1}^{151} R_i / (E - E_i) (E / E_i)^(L+2),

with poles E_i and residues R_i: analytic (harmonic oscillator) for Z1 Z2 = 0; for charged systems from a
Lagrange-mesh diagonalisation, with shooting-refined energies and residues below 150 MeV (`tcf_berw.background`,
cached on disk).

The power L+2 removes the first L+2 Taylor terms of each pole at E = 0, including
the constant. For a neutral system, L+1 subtractions suffice for convergence.
The extra subtraction reduces the neutral tail from order N^(-1/2) to N^(-3/2)
for N retained poles at fixed energy and trap frequency. In the S wave the
calibrated calculation therefore removes the constant and linear terms.
Calibration determines U_corr. Use the same U0 and pole cutoff in both stages.
The calibration-free neutral method evaluates the analytic BERW function directly.

## 3. Calibration

The standard calibration uses a separable Gaussian form factor of range 1 fm,
strength 1 and point Coulomb for charged systems. The fit absorbs the calibration
interaction's trap dependence through the freedom to redistribute analytic terms.

For the standard range, the solver checks the trapped spectrum by varying the
Lagrange mesh and radial box. For ranges below 0.5 fm the solver instead finds
the roots of $1+\lambda\langle g|(H_{\rm bg}-E)^{-1}|g\rangle=0$ up to
$1.1 E_{\rm cap}$ using the trapped Green function. At each calibration level,
$U_{\rm corr}(E_j)=K_{\rm cal}(E_j)-U_0(E_j)$.

### Transfer and calibration covariance

At each frequency, let $n$ count the finite calibration levels in the window.
Window extension is experimental and disabled by default. Apply any requested extension (`cal_levels_min`) before testing the minimum
(`cal_min_levels`). An incomplete extension leaves the original window in effect.
The default minimum is $L+3$, as in the principal benchmarks. Set `cal_min_levels=1` to accept a single in-window level.

The first available level above the window serves as a guard point for
interpolation near the upper boundary. Let $g=1$ when this point exists and
$g=0$ otherwise. The fit uses $N=n+g$ levels. The application energy cap does
not change.

The default `cal_degree="auto"` selects a polynomial independently at each
frequency. For $n\ge2$, the candidates run from $\min(L+1+g,N-2)$ through
$N-2$. Remove each interior point in turn, fit the remaining data and predict
the omitted value. Both endpoints remain in training. Choose the degree with
the smallest mean squared prediction error, preferring the lower degree for
an exact tie. Stop the search at the first rank-deficient training fit.
A single admissible degree needs no comparison. One in-window level supports
only a constant or a straight line to a guard point.

For the final Chebyshev fit, map the lowest level and the window top to
$-1$ and $+1$. During cross-validation the two sampled endpoints define the
interval for conditioning. Both bases span the same polynomial space.
The degree selection uses only that frequency's calibration values. The
covariance calculation can still correlate errors between frequencies.

To specify a final degree, pass an integer as `cal_degree` or `--cal-degree`.
The guard is included in the point count and never increments this degree.
A positive degree $d$ requires at least $d+2$ points per retained frequency.

For the principal benchmarks, `cal_degree="paper"` selects automatic degrees
with at least $L+3$ calibration levels in each window, without extension.
Use the supplied calibration tables for the published inputs.

The [calibration-error model](../tcf_berw/protocol/calerr.py) uses the following construction.

1. Let $N$ include the additional point. For $N\ge5$, fit diagnostic coefficients
   $c_a$ through $m=\min(N-3,\max(30,d_{\max}+3))$ where $d_{\max}$ is the largest selected degree. Use the common lowest energy and the applicable
   window top. Estimate the relative floor $f$ as the pooled median of the final
   three $|c_a/c_0|$ per frequency with $N\ge11$. If none qualify, use the smallest
   per-frequency median among diagnostic fits. Without diagnostic fits an explicit
   floor is required.
2. An order is resolved if $a\le m-2$ and $|c_a/c_0|>3f$. Use its magnitude where
   resolved. Otherwise linearly extrapolate the signed ratios from up to four nearest
   lower frequencies that resolve the order. Use the larger of the absolute prediction
   and the median magnitude. One ratio supplies its own magnitude. Omit the covariance
   contribution if no ratio is available.
3. Project every resolved omitted order onto the transfer basis at the calibration
   points. The residual function at each application energy supplies its error shape.
   Normalize the amplitude with the absolute constant coefficient of the transfer-degree
   projection in the diagnostic variable, denoted by $\widetilde c_0$.
4. Model correlations between frequencies with a Gaussian kernel of length $\tau$
   for each order. Select $\tau$ and amplitude $\kappa$ by restricted likelihood
   from calibration residuals. Use at least one for the amplitude. Common and extended
   windows form separate covariance groups. A group without residual degrees of freedom
   borrows the other group's parameters. See the [window study](CAL_WINDOW_STUDY.md).
5. Factor the correlated covariance as $GG^T$ and add the diagonal variance
   $D_{0,i}=[f\,\widetilde c_0(\omega_i)]^2$.

## 3a. Neutral systems: the calibration-free method (the neutral default)

For Z1Z2 = 0 the full trap U function is the BERW function,

    U_BERW(E) = (-1)^(L+1) (2/b)^(2L+1) Gamma((2L+3)/4 - E/(2 omega)) / Gamma((1-2L)/4 - E/(2 omega)),  b = (mu omega)^(-1/2)

(`core.poles.exact_U_BERW`), and Secs. 2-3 are replaced by R_i = U_BERW(E_i, omega_i) at every level
in the window (`extract._berw_inputs`).  The calibration-error model is empty (G of rank 0; D0_i = 1e-30 (R_i^2 + median(|R|)^2), which keeps the variance finite near a zero of R), so J alone carries the remaining error.  No coverage rule applies: trap frequencies with fewer than L + 3
levels below E_cap are kept and a bound state is used directly (only the one closest to threshold, as in Sec. 3).
Secs. 4-6 are unchanged.

Charged systems require the calibration-based method. Neutral systems use the
analytic BERW function by default. For neutral systems, select
`method="calibration-based"` when providing calibration inputs. The
`cal_degree="paper"` preset also selects the calibration-based method.
Validation on the 15 neutral paper systems: `reproduce_paper/berw_route.py`, Supplement Sec. S7.

## 4. Model of the raw data and the fit with Gaussian priors

At the application levels, R_i = (U0 + U_cal)(E_i, omega_i) (in fm^-(2L+1)) is expanded on the terms

    R = sum_{a=0}^{a_max} sum_{b=0}^{b_max} c_ab T_a(t_E) q^b + G xi + noise,   q = omega^2 / omega_max^2,

with (a_max, b_max) = (15, 6) by default (`fit(..., truncation=...)`), xi ~ N(0, I) (eliminated exactly by
generalized least squares) and noise ~ N(0, D0 + (J median|R|)^2).  The b = 0 terms are K_free; b >= 1 the trap
contamination.  The seed terms {(0,0), (1,0), (2,0), (0,1), (1,1)} are unregularized; every other coefficient
has the Gaussian prior c_ab ~ N(0, sigma_ab^2), sigma_ab = A r^a rho^b.  For given (J, A, r, rho) the coefficients
minimize

    chi^2(c) = (R - F c)^T Sigma^-1 (R - F c) + sum_{(a,b) not seed} (c_ab / sigma_ab)^2,   Sigma = G G^T + D0 + (J median|R|)^2,

This is the posterior mean under the Gaussian model. The solver retains every term
in the chosen truncation. It whitens the data with Householder reflectors from
the QR factorization of `[D^(-1/2) G; I]` and applies QR to the column-scaled
augmented matrix `[X; diag(1/sigma)]`. If the estimated condition number of the
triangular factor exceeds 1e8, the solver uses an SVD with a relative cutoff
of 1e-13. Otherwise it solves the triangular system directly. One refinement
step uses the residual `R - F c` formed before whitening. These operations use
double precision.

## 5. Choice of (J, A, r, rho)

Leave-one-trap-frequency-out cross-validation (`fit.Context.loss`): up to 12 trap frequencies (all if <= 12,
otherwise 12 spread evenly over the sorted list) are left out in turn; the rest is fitted at (J, A, r, rho) and the
raw values of the left-out levels are predicted.  The loss (the chi^2 of these predictions) is

    L = sum_h (R_h - F_h c^(-h))^T (G_h G_h^T + D0_h)^-1 (R_h - F_h c^(-h)),

The validation weights use the calibration covariance alone. The predictions depend on J, while the weights used to compare them are fixed.
Grid (`fit.Grid`): J in {0, 1e-12, 1e-11, 1e-10, 1e-9} (J = 0: the calibration error alone weights the fit); log10(A / A_seed) in {-6, -4, -2, 0, 2, 4, 6, 8, 12, 16, 20}
with A_seed the largest |c| of the unregularized fit on the seed terms alone; r in {0.005, 0.01, 0.02, 0.03, 0.05, 0.1,
0.15, 0.2, 0.3, 0.45, 0.7}; rho in {1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1}.  Search (`fit.search`): the
loss is evaluated on the whole grid and its minimum taken (ties: the first key in itertools order).  The loss has
several separated local minima.  A choice on a grid edge is reported in `hyper["alerts"]`.

## 6. Estimate and uncertainty

* K_free = the b = 0 part of the fit to all levels at the chosen (J, A, r, rho).
* Band = delete-one-trap-frequency jackknife with local reselection (`fit.replicate`): for each of the n_omega trap
  frequencies, it is removed and (J, A, r, rho) are re-chosen by the same cross-validation of the remaining data
  (held-out set: up to 12 of the remaining trap frequencies, spread evenly) within the grid neighbourhood (one step
  in each parameter) of the full-data choice; then the remaining data are refitted.  The calibration-error model and
  the truncation orders are not redone. See the [sensitivity studies](UQ_CHECKS.md)
  for a comparison with full-grid reselection.
  band = sqrt((n - 1)/n sum_h (K^(-h) - mean)^2).
* The posterior sd of the fit at the choice is reported as a diagnostic (`Result.post_probe`, `FreeK.post_sd`); it
  is not part of the band.

For positive energies, `FreeK.phase_band_deg` takes half the absolute phase
difference at the extracted K plus and minus its jackknife band, on a common
phase branch. This is a symmetric approximation for small uncertainties.

The dense curve K_free(E) and the per-level decomposition (K_raw, fitted free part, fitted contamination, residual)
use the same fit.  `tb.cv_table(res)` / `tb.plot_cv(res)` show the cross-validation profiles and the jackknife
samples.

## 7. What is validated, and the known limits

* The exact application K is used only for validation (`Result.benchmark`).
* Accuracy and coverage on the 40 paper systems (Woods-Saxon, Gaussian, Perey-Buck nonlocal; Z1 Z2 = 0, 4, 8;
  L = 0-4): median relative K error 8.9e-10, largest 2.1e-7. Coverage is 97.5% / 100% / 100% of the 120 values within 1 / 2 / 3
  bands.  Self-consistency test (120 synthetic values): 92.5% / 100% / 100%.  `reproduce_paper/results/table.csv`, `consistency.csv`,
  Supplement Sec. S6.
* The band is weakest at the lowest probe energy (10 MeV), where fewest trap frequencies constrain omega -> 0.
* Higher truncations may select another minimum of the cross-validation loss.
  Use `tb.truncation_scan` to check stability (Sec. 8).
* Charged pole sets are expensive (minutes per trap frequency); they are computed once and cached.

## 8. Truncation scan (`tcf_berw.scan.truncation_scan`)

The problem is prepared once (background, calibration, calibration-error model) and the full fit of Secs. 4-6 is
repeated at each truncation (`extract.with_truncation` rebuilds only the design).  K and the band are compared at 60
energies across the fitted window plus the probes; shift = |K - K_ref| / max(band_ref, band); a truncation with a
shift above 1 anywhere is reported (`TruncationScan.alerts`, a TCFBERWWarning). See [Sensitivity studies](UQ_CHECKS.md) for the benchmark comparisons.
