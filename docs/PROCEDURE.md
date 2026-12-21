# Extraction methodology

The extraction separates the free-space effective-range function from the
trap dependence of the interaction. Sections S1–S3 of the Supplemental Material
derive the equations. See [Statistics in plain language](STATISTICS_IN_PLAIN_LANGUAGE.md)
for an introduction to the statistical methods.

Write $y_i=\mathcal K_{\rm raw}(E_i,\omega_i)$ for the raw response at
retained application level $i$ (`Problem.R` in Python). For a calibrated
spectrum the quantization condition gives

$$
y_i=U_0(E_i,\omega_i)+U_{\rm corr}(E_i,\omega_i)
=\mathcal K(E_i)+\sum_{a\ge 0,\,b\ge 1} b^S_{ab} E_i^a \omega_i^{2b}.
$$

The positive powers of frequency describe trap contamination. The
frequency-independent part gives the free-space function. The neutral
default evaluates the analytic BERW function directly for $y_i$.

## 1. Inputs and fixed settings

- Supply pairs $(\omega_i,E_i)$ in MeV for one elastic channel with angular
  momentum $L$. Remove the center-of-mass energy. Frequencies equal within
  a relative tolerance of $10^{-9}$ are merged. At least three must remain.
- Specify the reduced mass and charge product $Z_1Z_2$. In natural units the
  reduced mass `M_R` is in $\mathrm{fm}^{-1}$, $Q_E=2M_R E=k^2$ is in
  $\mathrm{fm}^{-2}$ and $y_i$ is in $\mathrm{fm}^{-(2L+1)}$.
- The default window is $|E_i|\le E_{\rm cap}=40\,\mathrm{MeV}$. For a
  calibrated fit, the calibration must cover each retained level at its
  frequency. Check `result.hyper["alerts"]` for exclusions.

Only the bound branch closest to threshold is used. If the lowest frequency
has $n+1$ negative levels, the code discards the lowest $n$ levels at every
frequency, including any that become positive. This assumes the levels rise
without crossing as the trap tightens. Supply all low-lying levels so the
branch count is meaningful.

The default repulsive calibration has no negative level. For a calibrated fit
with bound states, `tb.match_calibration(levels, system)` searches for a strength
that places the lowest calibration level at or below the lowest application
level at every frequency. See [bound states](USER_GUIDE.md#bound-states).

## 2. Background pole sum

The background Hamiltonian contains the trap and point Coulomb interaction,

$$
H_{\rm bg}=T+\tfrac12 M_R\omega^2 r^2+Z_1 Z_2\alpha_{\rm EM}/r.
$$

Denote its pole energies by $\epsilon_j$ and residues by $R_j$. The default
sum retains $N_{\rm pole}=151$ poles at each frequency,

$$
U_0(E,\omega)=-\sum_{j=1}^{N_{\rm pole}}
\frac{R_j}{E-\epsilon_j}\left(\frac{E}{\epsilon_j}\right)^{L+2}.
$$

Neutral poles and residues are analytic. For charged systems the package
uses Lagrange-mesh diagonalization, refines energies and residues below
150 MeV by shooting and [caches the results](USER_GUIDE.md#caches).

`System.mu` is the highest Taylor degree removed, $L+1$. Counting from
degree zero gives $L+2$ subtractions and hence the exponent $L+2$.
For example, the calibrated S wave removes the constant and linear terms.
For neutral systems $L+1$ subtractions already suffice for convergence.
The extra subtraction reduces the neutral tail at fixed energy and frequency
from order $N_{\rm pole}^{-1/2}$ to $N_{\rm pole}^{-3/2}$. Use the same
pole prescription in calibration and extraction.

## 3. Calibration

The standard calibration uses a separable Gaussian form factor of range 1 fm,
strength 1 and point Coulomb for charged systems. The fit absorbs the calibration
interaction's trap dependence through the freedom to redistribute analytic terms.

With `solver="auto"` the standard range uses the Lagrange mesh, with checks
on the mesh size and radial box. Below 0.5 fm the solver uses the trapped
Green function to find the roots of
$1+\lambda\langle g|(H_{\rm bg}-E)^{-1}|g\rangle=0$ up to $1.1 E_{\rm cap}$.
The 0.5 fm switch selects a solver. Check the
[level–pole separation](NUMERICS.md#calibration-tcf_berwcalibration-tcf_berwcoreseparable_green-tcf_berwcoreseparable_free_k)
to assess numerical reliability.

At each calibration level,
the correction is $U_{\rm corr}(E,\omega)=\mathcal K_{\rm cal}(E)-U_0(E,\omega)$.
`Calibration.U_cal(E, omega)` evaluates its interpolant at application levels.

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

See [calibration settings](USER_GUIDE.md#calibration-settings) for the
`cal_degree="paper"` preset.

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
4. For each omitted order, use a Gaussian correlation in frequency with
   length $\tau$ (`ell_MeV`). Fit $(\widehat\tau,\widehat\kappa)$ jointly by
   restricted maximum likelihood on calibration residuals. The default grid
   includes independent frequencies at $\tau=0$ and extends to $10^4$ MeV.
   It tests 81 logarithmically spaced amplitudes from 0.1 to 10. **After**
   selection, keep $\widehat\tau$ and use $\kappa=\max(1,\widehat\kappa)$.
   Restricting the search to amplitudes above one could change the selected
   correlation length.
5. Ordinary and extended windows have separate parameter fits and zero
   cross-group covariance. The coefficient estimates in step 2 can use
   lower frequencies in either group. A group without residual degrees of
   freedom borrows the other group's parameters. See the [window study](CAL_WINDOW_STUDY.md).
6. Write the correlated covariance as $GG^T$, with the amplitude included
   in $G$. The vector of diagonal variances has entries
   $D_{0,i}=[f\,\widetilde c_0(\omega_i)]^2$.

## 3a. Calibration-free neutral systems

For $Z_1Z_2=0$, the default method replaces the pole sum and calibration
with $y_i=U_{\rm BERW}(E_i,\omega_i)$. With oscillator length
$b_{\rm ho}=(M_R\omega)^{-1/2}$, `core.poles.exact_U_BERW` evaluates

$$
U_{\rm BERW}(E,\omega)=(-1)^{L+1}
\left(\frac{2}{b_{\rm ho}}\right)^{2L+1}
\frac{\Gamma((2L+3)/4-E/(2\omega))}
     {\Gamma((1-2L)/4-E/(2\omega))}.
$$

There is no calibration coverage cut. The bound-branch selection still applies.
The correlated factor has zero columns and the rounding variance is
$D_{0,i}=10^{-30}(y_i^2+\bar y^2)$, where $\bar y=\operatorname{median}_i|y_i|$.
This gives a finite weight near a zero of the response. The remaining fit
uses the same procedure as for calibrated data. See the
[15 neutral comparisons](../reproduce_paper/berw_route.py) in Sec. S7.

## 4. Fitting the raw data

Define $E_{\min}=\min(0,\min_i E_i)$ and $\omega_{\max}=\max_i\omega_i$
over retained application levels. The dimensionless coordinates and design
matrix are

$$
t_E=2\frac{E-E_{\min}}{E_{\rm cap}-E_{\min}}-1,\qquad
q=\left(\frac{\omega}{\omega_{\max}}\right)^2,\qquad
F_{i,(a,b)}=T_a(t_{E_i})q_i^b.
$$

The default `truncation=(15, 6)` includes all integer pairs from $(0,0)$
through $a_{\max}=15$ and $b_{\max}=6$. Terms with $b=0$ give the
free-space function. The remaining terms describe trap contamination.

The raw data have mean $F\mathbf c$ and covariance $\Sigma$. Define
$\bar y=\operatorname{median}_i|y_i|$ for either method. Then

$$
D=\operatorname{diag}(\mathbf D_0)+J^2\bar y^2 I,\qquad
\Sigma=GG^T+D.
$$

Here $G$ multiplies a vector of independent standard Gaussian variables
that are eliminated by generalized least squares. The additional noise
scale $J\bar y$ describes residual discrepancies in the fit.

The five seed terms $\mathcal S=\{(0,0),(1,0),(2,0),(0,1),(1,1)\}$ have
no prior. Every other coefficient has a zero-mean Gaussian prior with
standard deviation $\sigma_{ab}=A r^a\rho^b$. For fixed hyperparameters,
the posterior mean minimizes

$$
\chi^2(\mathbf c)=(\mathbf y-F\mathbf c)^T\Sigma^{-1}(\mathbf y-F\mathbf c)
+\sum_{(a,b)\notin\mathcal S}\left(\frac{c_{ab}}{\sigma_{ab}}\right)^2.
$$

The [numerical solver](NUMERICS.md#extraction-tcf_berwprotocol) whitens
the data and design, adds the prior rows and factorizes the scaled matrix
by QR. One refinement step uses the residual formed before whitening.

## 5. Selecting the hyperparameters

Leave out each of up to 12 frequencies in turn, evenly spaced in the
sorted frequency list. Use all frequencies as validation folds when
there are 12 or fewer. On each training set recompute $\bar y$ and
$A_{\rm seed}$, the largest absolute coefficient in an unregularized
fit to the seed terms alone. Predict the omitted raw values using the
training fit $\mathbf c^{(-h)}$. With $h$ indexing the held-out frequencies,
the validation loss is

$$
\mathcal L=\sum_h \mathbf e_h^T
\left[G_hG_h^T+\operatorname{diag}(\mathbf D_{0,h})\right]^{-1}\mathbf e_h,
\qquad \mathbf e_h=\mathbf y_h-F_h\mathbf c^{(-h)}.
$$

The predictions depend on $J$. The validation weights stay fixed across
the grid, so a larger noise scale cannot lower the loss by increasing
the denominator.

| Parameter | Grid values |
|---|---|
| $J$ | 0, 1e-12, 1e-11, 1e-10, 1e-9 |
| $\log_{10}(A/A_{\rm seed})$ | −6, −4, −2, 0, 2, 4, 6, 8, 12, 16, 20 |
| $r$ | 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7 |
| $\rho$ | 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1 |

The loss can have several local minima. `fit.search` evaluates the full
grid and takes the first minimum in grid order. Inspect `result.hyper["alerts"]`
for choices on the search boundary.

## 6. Estimate and uncertainty

Fit all retained levels at the selected grid point. The $b=0$ terms yield
$\widehat{\mathcal K}(E)$. For the jackknife, delete one frequency at a
time and repeat cross-validation on the remaining data within one grid step
of the original choice in each parameter. Refit each sample with the same
calibration-error model and truncation orders. For $n_\omega$ frequencies,
let $\overline{\mathcal K}$ be the mean of the deleted-frequency fits. The
reported band is

$$
s_{\mathcal K}(E)=\sqrt{\frac{n_\omega-1}{n_\omega}
\sum_h\left[\widehat{\mathcal K}^{(-h)}(E)-\overline{\mathcal K}(E)\right]^2}.
$$

The band measures sensitivity to removing frequencies. It assumes negligible
input-energy errors. See the [sensitivity studies](UQ_CHECKS.md) for full-grid
reselection. The posterior standard deviation (`Result.post_probe`,
`FreeK.post_sd`) is a separate diagnostic.

For positive energies, `FreeK.phase_band_deg` takes half the absolute
difference between phases at $\widehat{\mathcal K}\pm s_{\mathcal K}$ on
a common phase branch. This symmetric approximation assumes small uncertainties.

The dense curve and the per-level decomposition into raw value, fitted free
part, trap contamination and residual use the same fit. Inspect cross-validation
profiles and jackknife samples with `tb.cv_table(res)` or `tb.plot_cv(res)`.

## 7. Validation and limits

The exact application $\mathcal K$ enters only in validation (`Result.benchmark`).
The [40 benchmarks](../reproduce_paper/results/table.csv) include Woods–Saxon,
Gaussian and nonlocal Perey–Buck interactions, $Z_1Z_2=0,4,8$ and $L=0$ through
4. At 10, 20 and 30 MeV the median relative error in $\mathcal K$ was
$8.9\times10^{-10}$ and the maximum was $2.1\times10^{-7}$.

Of the 120 comparisons, 117 fell within one band and all within two.
For the [synthetic test](../reproduce_paper/results/consistency.csv) the
counts were 111 and 120. The three probes in each fit are correlated.
At 10 MeV fewer frequencies constrain the extrapolation to $\omega=0$.
See Sec. S6 of the Supplemental Material.

## 8. Truncation scan

`tb.truncation_scan` prepares the background, calibration and calibration-error
model once. It rebuilds the design and repeats the full fit for each pair of
orders. Higher orders can select a different minimum of the validation loss.
Compare $\widehat{\mathcal K}$ and its band with the reference fit at 60
energies across the fitted interval and at the probes within it. The shift is

$$
\frac{|\widehat{\mathcal K}-\widehat{\mathcal K}_{\rm ref}|}
{\max(s_{\mathcal K},s_{\mathcal K,\rm ref})}.
$$

A shift above one anywhere triggers a `TCFBERWWarning` and an entry in
`TruncationScan.alerts`. See [sensitivity studies](UQ_CHECKS.md) for the benchmarks.
