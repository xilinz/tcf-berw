# Sensitivity of the extraction and uncertainty bands

The [fit comparisons](../reproduce_paper/results/sensitivity/fits.csv)
use automatic calibration at each trap frequency. The baseline requires
L + 3 levels in the calibration window, as in the paper. For each of 40
systems the probes are 10, 20 and 30 MeV. Errors are measured against
free-space solutions. Each reported band is one delete-one-frequency
jackknife uncertainty. The probes within a fit are correlated. In the tables, `shift_max_band` uses the larger band
and `shift_paper_band` uses the baseline band. `band_ratio` is the new
width divided by the baseline width. `selection_changed` compares the
physical parameter choices, allowing for differences in grid indexing.

## Expansion orders

The two orders limit the Chebyshev degree in energy and the power of the
squared trap frequency. Each comparison keeps the calibration and application
levels fixed, repeats cross-validation, and recomputes the jackknife band.
The shift is the absolute change in K divided by the larger of the two bands.

| Mode | Orders | Median shift | Maximum shift | Median relative error | Within one band | Within two bands |
|---|---|---:|---:|---:|---:|---:|
| baseline | 15, 6 | 0 | 0 | 8.93e-10 | 117 | 120 |
| medium | 20, 7 | 0.053 | 1.18 | 8.12e-10 | 109 | 119 |
| large | 25, 9 | 0.049 | 1.27 | 1.03e-9 | 108 | 119 |

The largest changes at 10 MeV illustrate two different sensitivities.

- **Central value.** For the Woods–Saxon interaction with charge product 8,
  the G wave shifted by more than one band at both higher orders. The
  P wave exceeded one band at the largest order.
- **Band width.** In the neutral Perey–Buck G wave, the central estimate
  barely changed while the band contracted to 43% of its baseline value.
  The error was then 3.98 bands at both higher orders.

The [interval scans](../reproduce_paper/results/sensitivity/window_scan.csv)
use 60 equally spaced energies from the lowest to the highest retained
level, plus the probe energies in this interval. Four systems at (20, 7) and five at (25, 9) exceeded
one band somewhere in the scan. The largest shifts were 1.87 and 1.48,
respectively.

The widths can be
more sensitive than the central values. The largest increase was a factor
of 27 for the charged Gaussian G wave at (20, 7). This occurred at the
lowest retained level, 8.270 MeV. The phase band increased from 7.16e-10
to 1.93e-8 degrees. The absolute K errors were 0.62 and 0.91 of the
respective bands. The [peak comparisons](../reproduce_paper/results/sensitivity/band_peaks.csv)
give the energy of the largest band ratio for each scan with a tenfold
increase, together with reference checks at that energy. A flag
identifies a sensitivity to the choice of fit. Check the selected
parameters and the energy dependence of both bands before reporting an
uncertainty. Agreement at three probes alone can miss a change near an
endpoint.

## Search grid

The `wide` check keeps the expansion orders at (15, 6). Across 120 probes,
the median shift was zero. The largest shift occurred in the neutral
Woods–Saxon F wave at 10 MeV. It was 0.89 of the baseline band, which
was the larger of the two bands in this case. The median relative
error was 8.70e-10, with 113 errors within one band and all 120 within two.
No shift exceeded one band in the interval scans.

The standard grid contains 5,445 points. In 21 systems the selected point
lies on a boundary, counting zero added noise as a physical limit.
The wider grid adds J = 1e-8 and extends log10(A/A_seed) to −8 and 24,
r to 0.002 and 1, and rho to 3e-5 and 3. The wider grid contains 11,154 points.
The selected parameters changed in 13 systems. The ratios of new to
original widths ranged from 0.345 to 5.35. Enlarging the grid also changes
the neighbors available in the jackknife, even if the minimum stays at
the same point.

## Jackknife reselection

The full-data fit uses the entire grid. After omitting each frequency the
standard method searches up to 81 neighboring points, including the original
one. The parameter choice changed in 367 of 813 omissions. For a subset
we repeated every deletion with all 5,445 choices. Both calculations use
the same full-data estimate. The calibration and its covariance model stay
fixed in each deletion.

Across six systems (88 deletions), the ratio of full-grid to local
bands at the three probes ranged from 0.52 to 1.93, with median 0.94.
Either procedure covered 15 of 18 comparisons within one band and all 18
within two. These systems do not establish a bound on the ratio for other
applications.


See the [jackknife comparison](../reproduce_paper/results/sensitivity/jackknife_grid.csv).
Here `n_local` and `n_full` count changes relative to the central choice,
and `n_distant` counts full-grid winners outside its local neighborhood.

## Numerical references

For all 120 probe energies we repeated the free-space calculation with
`tol=1e-11`. The largest relative change was 3.23e-12, and no change
exceeded 0.0048 of a baseline band. The
[refinement diagnostics](../reproduce_paper/results/sensitivity/reference_convergence.csv)
test the numerical domain and, for nonlocal kernels, the quadrature panels
within the same solver. They do not test convergence of the trapped
background pole sum or the treatment of bound states.

## Level precision

The [noise test](../reproduce_paper/results/sensitivity/level_noise.csv)
multiplies each application energy by 1 + εz with independent standard
normal z. Four draws at each nonzero ε use the same random seeds across
amplitudes. The calibration is fixed. This quick fit selects a reduced
basis and omits the jackknife. Each entry below is the median relative
error in K over the draws and probes. The first column uses unperturbed
levels at the three probes.

| Case | ε = 0 | 1e-12 | 1e-10 | 1e-8 | 1e-6 |
|---|---:|---:|---:|---:|---:|
| ws_Z0_L0 | 8.8e-10 | 1.6e-9 | 5.4e-8 | 2.1e-6 | 3.8e-5 |
| ws_Z8_L0 | 2.1e-10 | 1.1e-10 | 1.2e-8 | 2.7e-7 | 2.2e-5 |
| ws_Z0_L2 | 3.3e-10 | 1.9e-9 | 3.5e-8 | 1.0e-6 | 3.9e-5 |
| pb_Z8_L2 | 6.6e-10 | 1.5e-9 | 2.9e-8 | 3.2e-6 | 4.4e-5 |
| ws_Z8_L4 | 7.0e-8 | 6.3e-8 | 8.3e-7 | 8.1e-5 | 7.9e-3 |

The charged G wave was particularly sensitive. Its unperturbed error also
limits what this experiment can establish at the smallest perturbations.
Systematic shifts in an entire spectrum require a separate convergence study.

## Reproduction

Run from the source checkout. Replace the case name with any identifier
in the relevant table.

```bash
python scripts/uq_checks/sensitivity.py ws_Z8_L1 large --jobs 5
python scripts/uq_checks/sensitivity.py pb_Z0_L4 jackfull --jobs 5
python scripts/uq_checks/sensitivity.py pb_Z8_L0 reference
python scripts/uq_checks/level_noise.py
```

The modes `baseline`, `medium`, `large` and `wide` select the four fits above.
The separate [`ext3_kappa` check](CAL_WINDOW_STUDY.md#sensitivity-to-the-covariance-amplitude) widens the calibration amplitude grid for
extended windows. Its maximum shift also rounds to 0.89.
For a full-interval comparison use [truncation_scan](USER_GUIDE.md#truncation-orders-truncation)
with the same calibration and minimum level count as in the baseline.
See [calibration windows](CAL_WINDOW_STUDY.md) for the remaining fits.
In all tables K and its band use $\mathrm{fm}^{-(2L+1)}$. Phase errors are absolute angular
differences modulo 180 degrees. Phase bands use the extracted K displaced
by its uncertainty in each direction. Large displacements near a zero of K
can give strongly asymmetric phase changes. The band is a diagnostic in
this regime.
