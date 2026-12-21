# Validation of the extraction

The benchmark compares the extracted effective-range function with a free-space
calculation for the same interaction. The extraction uses the trapped spectra
and, for the calibration-based method, the auxiliary calibration. The exact
application solution enters the error calculation only.

## From the equations to the tests

The section numbers refer to the [Supplemental Material](../README.md#paper-and-supplemental-material).
The last column distinguishes automated tests from numerical studies.

| Calculation | Section and relation | Implementation | Check |
|---|---|---|---|
| Coulomb-modified phase shift | Main text, definition of K | [kfunc](../tcf_berw/kfunc.py) | [Reference tests](../tests/test_truth.py) |
| Calibration degree and numerical checks | S1, S2 and S5 | [Calibration](../tcf_berw/calibration.py), [matched pole check](../tcf_berw/pole_check.py) | [Numerical controls](../tests/test_numerical_controls.py) |
| Neutral finite-range check | S2.3, S6.7 | [Root refinement](../tcf_berw/core/neutral_precision.py) | [Range comparison](../reproduce_paper/finite_range.py) |
| Subtracted background | S1, pole sum for U₀ | [poles](../tcf_berw/core/poles.py) | [Pole truncation study](../reproduce_paper/pole_truncation.py) |
| Transfer of K_cal − U₀ | S2, calibration window | [calibration](../tcf_berw/calibration.py) | [Window tests](../tests/test_cal_window.py) |
| Low-energy phase shifts and shallow binding | S3, S6.6 and Fig. S4 | [Pole conditions](../reproduce_paper/shallow_bound_references.py) | [Paired comparisons](../tests/test_shallow_reproduction.py) |
| Bound-state selection | S2, subthreshold levels | [calibration](../tcf_berw/calibration.py) | [Bound-state tests](../tests/test_bound_states.py) |
| Calibration errors | S3, omitted-order covariance | [calerr](../tcf_berw/protocol/calerr.py) | [Independent and extended frequencies](../tests/test_cal_window.py) |
| Regularization and prediction loss | S3 and S5, ridge objective and grouped cross-validation | [fit](../tcf_berw/protocol/fit.py) | [Linear algebra and selection tests](../tests/test_protocol.py) |
| Jackknife band | S3 and S6, delete-one-frequency variance | [FreeK](../tcf_berw/kmodel.py) | [Synthetic study](../reproduce_paper/consistency_case.py) and [coverage tests](../tests/test_paper_results.py) |
| Application spectra and exact references | S4 and S5, independent trapped and free solutions | [levels](../tcf_berw/solvers/levels.py) and [free](../tcf_berw/solvers/free.py) | [End-to-end benchmarks](../tests/test_end_to_end_matrix.py) |
| Analytic neutral background | S7, BERW gamma-function ratio | [extraction](../tcf_berw/extract.py) | [Neutral method tests](../tests/test_berw_route.py) |
| Expansion orders | S8, change in K relative to the larger band | [scan](../tcf_berw/scan.py) | [Truncation tests](../tests/test_scan.py) |

## Benchmark populations

The main-text comparison uses Woods–Saxon and Perey–Buck interactions with
charge products 0 and 8. Table S3 and Figure S2 also include Gaussian wells
and systems with charge product 4. Each system contributes results at 10, 20
and 30 MeV. The finite-range benchmarks use `cal_min_levels="L+3"`, `cal_degree="auto"` and the archived calibration values.

| Population | Comparisons | Within one band | Within two | Within three |
|---|---:|---:|---:|---:|
| Main-text subset, 20 systems | 60 | 58 | 60 | 60 |
| Full application set, 40 systems | 120 | 117 | 120 | 120 |
| Synthetic data, 20 systems and two draws each | 120 | 111 | 120 | 120 |
| Neutral calibration-free method, 15 systems | 45 | 39 | 43 | 43 |

For the full application set, the median relative error in K is 8.93 × 10⁻¹⁰
and the maximum is 2.14 × 10⁻⁷. The largest absolute phase error is approximately
5.1 × 10⁻⁷ degrees. See the [application results](../reproduce_paper/results/table.csv),
[synthetic results](../reproduce_paper/results/consistency.csv) and
[neutral comparison](../reproduce_paper/results/berw_route.json).

The three energies share a fit. The observed fractions describe these benchmark
systems and cannot be interpreted as independent coverage probabilities for new systems.
The tests used precise single-channel spectra with L = 0–4. Noisy spectra, coupled
channels and ground-state-only data remain outside the validated regime.

## Checking a new calibration

The archived tables above use the publication settings. For new data, inspect
`res.hyper["calibration_degrees"]`. The number of admissible degrees depends
on the number of calibration levels at each frequency. A zero candidate count
indicates a prescribed degree or a fit with too few levels for a comparison.
One candidate can also remain if higher orders fail the rank check.

The [adaptive calibration tests](../tests/test_adaptive_calibration.py)
compare neutral values with the analytic Gaussian principal value, a charged
G wave with independent radial matching, and the charged threshold limit
with continuation from negative energies. They also check the prediction
error by explicit refitting, the covariance for a high-degree example,
and rejection of unconverged grids. See [numerical methods](NUMERICS.md)
for the settings and the limits of the other solvers.

## Repeating the checks

Run `python -m pip install ".[dev,paper]"` from a checkout, then `python -m pytest`.
The `paper` extra enables the figure coverage test. Use `-m "not slow"` for a shorter run.
The [reproduction guide](../reproduce_paper/README.md) distinguishes rebuilding plots
from saved data and repeating the fits. For a new system, repeat the extraction at
different energy caps and orders. Inspect the [selection diagnostics](USER_GUIDE.md#diagnostics)
and the [sensitivity studies](UQ_CHECKS.md) before interpreting the uncertainty.

## Numerical sensitivity

[Parameter and truncation checks](UQ_CHECKS.md) compare the extraction
orders, search grid, jackknife, numerical references and input precision.
[Calibration-window checks](CAL_WINDOW_STUDY.md) vary the number of levels,
the covariance grouping and the available frequencies. The
[comparison tables](../reproduce_paper/results/sensitivity/) contain
individual results. Coverage at three energies does not establish
convergence over the entire energy interval.
