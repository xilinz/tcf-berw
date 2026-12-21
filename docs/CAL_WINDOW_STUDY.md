# Calibration windows and trap frequencies

The calibration fits a polynomial in energy independently at each trap
frequency. Three controls affect the transfer to the application levels.

- `cal_degree="auto"` chooses the degree at each retained frequency.
- `cal_min_levels` sets the minimum number of calibration levels inside the
  final window. The default is `"L+3"`, as in the principal benchmarks.
  Set `cal_min_levels=1` to allow a single in-window calibration level.
- `cal_levels_min` is experimental and off by default. It requests an extension of the window where necessary.
  The extra interpolation point above the final window does not count toward
  the minimum. The application energy cap remains 40 MeV in these examples.

All results use the calibration-based method, including the neutral systems.
See [fit comparisons](../reproduce_paper/results/sensitivity/fits.csv) for
each case at 10, 20 and 30 MeV. The shifts and band ratios in the file
always compare with the corresponding paper baseline.

## Minimum level count

Across 15 Woods–Saxon systems, requiring L + 3 levels gave a median relative
error in K of 1.61e-9. With a one-level minimum the median was 2.68e-9.
The corresponding counts within one band were 44 and 43 out of 45.
All errors were within two bands for both choices.

The one-level minimum enlarged four individual bands by more than a factor
of ten. The neutral P wave at 30 MeV changed by a factor of 13.1. In the
neutral F wave, increasing the retained frequencies from 15 to 45 enlarged
the bands by factors of 31.7, 15.1 and 87.7 at 10, 20 and 30 MeV.
The phase band at 30 MeV increased from 7.25e-9 to 6.36e-7 degrees.
When sparse frequencies are important to the result, compare the two
minimum counts and inspect the bands as well as the central values.

## Extending the window

We tested the neutral S and P waves and the S, P and D waves with charge
product 8 for the Woods–Saxon potential. These are 15 comparisons.

| Mode | Calibration prescription | Median relative error in K | Maximum | Within one band |
|---|---|---:|---:|---:|
| ext3 | Extend to L + 3 levels | 8.61e-10 | 1.93e-8 | 15 |
| ext5 | Extend to L + 5 levels | 1.58e-9 | 2.15e-8 | 12 |
| common | Extend to L + 3 and use one covariance group | 1.52e-9 | 3.13e-7 | 15 |

Extended and unextended frequencies normally form two covariance groups.
The single-group comparison keeps the level sets, polynomial degrees and
energy maps of `ext3`. It changes both the estimation of the covariance
parameters and the correlations between the groups. All extraction
parameters are then reselected. In the neutral P wave at 10 MeV, combining
the groups raised the relative error from 4.87e-9 to 3.13e-7 and widened
the band by a factor of 27.3. In the charged S wave at the same energy the
band widened by a factor of 36.8. The other waves show no consistent
advantage to a shared covariance. Extending to L + 5 also widened the
charged P-wave band at 10 MeV by a factor of 30.8 relative to the paper
baseline.

## Removing low frequencies

In the five systems above, restricting the application data to 5–10 MeV
trap spacings with the same extension rule (`high`) raised the median
relative error from 8.61e-10 to 6.22e-3. The charged D wave had only six
levels at five frequencies. The absolute phase error reached 83 degrees.
Extrapolating to zero trap frequency from these data is unreliable even
when the K band covers the reference.

As a control, we sampled the analytic neutral BERW function at three
interior energies per pole interval for the neutral S and P waves. This
provides an ideal zero-range calibration with dense energy coverage.
The application levels still come from the finite-range Woods–Saxon
interaction. For the frequency ranges 1–10, 3–10, 5–10 and 5–7 MeV,
the median relative errors were 1.43e-9, 1.86e-6, 5.04e-3 and 5.51e-4,
respectively (modes `ideal`, `idealmid`, `idealhigh`, `idealshort`).
Even with dense calibration data, high-frequency application levels alone
poorly constrain the zero-frequency limit.

## Sensitivity to the covariance amplitude

We recommend leaving window extension off for routine fits. In all five
`ext3` tests, the estimated amplitude $\kappa$ for the extended group
reached the largest grid value, 10. The `ext3_kappa` check extends this
logarithmic grid from 81 points over $[0.1,10]$ to 281 points over
$[0.1,10^6]$, preserving the spacing. It refits both covariance groups
and repeats the extraction and jackknife with the usual extraction grid.

Across the 15 comparisons the maximum shift from the unextended fit,
$|\mathcal K-\mathcal K_0|/\max(\sigma,\sigma_0)$, increases from 0.65
to 0.89. The largest shift on the expanded grid occurs in the neutral
Woods–Saxon S wave at 10 MeV. The [stored fits](../reproduce_paper/results/sensitivity/ext3_kappa/)
include the fitted amplitudes, energies, extracted values and bands.
The `wide` check in [UQ checks](UQ_CHECKS.md) varies the extraction
hyperparameters separately.

## Reproduction

Run these commands from the source checkout.

```bash
python scripts/uq_checks/sensitivity.py ws_Z0_L3 baseline
python scripts/uq_checks/sensitivity.py ws_Z0_L3 sparse
python scripts/uq_checks/sensitivity.py ws_Z0_L1 ext3
python scripts/uq_checks/sensitivity.py ws_Z0_L1 common
python scripts/calwin/ideal_zr.py 1 idealhigh 5 10 3
```

The first four commands write to `uq_checks_out/sensitivity/`. The last
writes to `calwin_out/`. The modes `mid`, `high` and `short` use the
extension rule of `ext3` and the ranges 3–10, 5–10 and 5–7 MeV.
`highplain` uses 5–10 MeV without extension and requires L + 3 levels.
To reproduce the expanded amplitude grid, run

```bash
for name in ws_Z0_L0 ws_Z0_L1 ws_Z8_L0 ws_Z8_L1 ws_Z8_L2; do
    python scripts/uq_checks/sensitivity.py "$name" ext3_kappa
done
```

Compare the resulting JSON files in `uq_checks_out/sensitivity/` with
the `baseline` rows of [fits.csv](../reproduce_paper/results/sensitivity/fits.csv)
at the same case and energy.

For the ideal test, supply L, a label, the lower and upper trap spacings
in MeV, and three sample energies per interval.
