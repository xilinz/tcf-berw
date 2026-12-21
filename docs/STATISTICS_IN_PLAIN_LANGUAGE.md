# Understanding the fit and its uncertainty

## What is inferred from the levels?

A trapped state at energy $E$ provides a value of the effective-range function
modified by the trap. Changing the trap frequency changes this modification.
The extraction combines levels from several frequencies to estimate the function
that would remain at zero trap strength.

The calculation separates two questions. How accurately can the trap function be
evaluated at each observed energy? How well do the available frequencies constrain
the extrapolation to free space?

## Calibration and correlated errors

For charged systems, a reference interaction with known free-space scattering
provides the calibration. A polynomial fitted at its discrete levels transfers
the calibration to the application energies. Truncating this polynomial introduces
errors that may vary smoothly with energy and trap frequency. Several levels can
therefore share part of the same error. Treating all levels as independent would
give excessive weight to information they share.

The default fit selects the degree separately at each frequency by predicting
interior levels that have been left out of the fit. This test cannot detect a
smooth numerical error shared by the training and validation levels. The
reference solver therefore checks its integration range and resolution
separately. The jackknife also cannot detect a bias common to all frequencies.

The program estimates the omitted polynomial contributions from the calibration
data. A Gaussian correlation function describes how their similarity decreases
with frequency separation. Its correlation length and overall amplitude are
estimated using the part of each calibration residual that the fitted polynomial
cannot absorb. This procedure is called restricted maximum likelihood. Extended
and common calibration windows form separate correlation groups.

For the neutral default, the analytic BERW relation supplies the trap function
directly. Only a small rounding variance remains in the calibration weights.

## Why regularize the fit?

The expansion contains 112 terms at the default orders. Different combinations
of coefficients can sometimes describe the levels almost equally well. The
free-space function can still be well constrained even when its individual
coefficients are difficult to determine.

Five low-order coefficients are unrestricted. The others receive Gaussian priors
centered at zero. A prior width specifies the scale at which a coefficient begins
to incur a substantial penalty in the fit. The widths $A r^a \rho^b$ depend on the energy order
$a$ and trap order $b$. For example, suppose $A$ is $10^{16}$ times the
reference amplitude and $r=0.01$. At $b=0$ the width equals the reference
amplitude at $a=8$ and decreases by a factor of 100 with each subsequent order.
When $\rho=1$, increasing the trap order leaves the width unchanged.

The covariance matrix describes the relative sizes and correlations of errors.
Its inverse supplies the least-squares weights. The numerical solver transforms the
data and basis functions to remove these correlations before solving the system.
This operation is called whitening.

## How are the four settings selected?

Three settings control the prior widths. The fourth, $J$, sets an additional
uncorrelated error scale equal to $J$ times the median absolute raw value.
Its **square** is added to each diagonal entry of the covariance matrix.

The program temporarily excludes all levels at one frequency, fits the remaining
levels and predicts the excluded values. The training levels alone determine the
noise scale and reference prior amplitude. This is repeated for up to twelve
frequencies spread across the data. Each candidate is scored using the same
calibration covariance, so increasing the assumed noise cannot reduce the score
simply by increasing its denominator. The program evaluates all 5,445 combinations
and selects the smallest total prediction error.

## What does the reported band measure?

The central estimate is the fit to all retained levels. To assess its sensitivity
to individual trap frequencies, the program omits each frequency in turn and
repeats the fit. It reselects all four settings within one grid step in each
direction from the full-data choice. This procedure is a grouped jackknife.

If $n$ frequencies remain in the original fit, the jackknife produces $n$
estimates $K_h(E)$. With their mean denoted by $\bar K(E)$, the reported band is

$$
\sigma(E)=\sqrt{\frac{n-1}{n}\sum_{h=1}^n [K_h(E)-\bar K(E)]^2}.
$$

`res.free.band(E)` returns this quantity. The posterior standard deviation
`res.free.post_sd(E)` describes the fitted Gaussian model at fixed settings.
It is a separate diagnostic. The quick fit does not estimate uncertainty.

## How should a result be assessed?

In the paper's 40 application systems, 117 of 120 errors were within one
jackknife band, 120 within two and all 120 within three. These empirical
fractions apply to the benchmark set. They do not imply a Gaussian probability
or a guaranteed accuracy for an unfamiliar interaction.

All jackknife fits share the calibration-error model, energy mapping and
truncation orders. A common systematic bias may survive every omission. Numerical
errors in the trapped levels must also be small compared with the desired accuracy.

1. Inspect `res.hyper["alerts"]` and the retained energy range.
2. Use `tb.plot_cv(res)` to identify isolated jackknife estimates and grid boundaries.
3. Vary the energy cap and compare the fits over their shared interval.
4. Use `tb.truncation_scan` to examine higher orders. A change larger than the
   band warrants further investigation.

For implementation details see the [procedure](PROCEDURE.md). For numerical
evidence see the [validation guide](VALIDATION.md) and [sensitivity studies](UQ_CHECKS.md).
