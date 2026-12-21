# Reproducing the paper

The principal application and synthetic fits use the supplied calibration
tables and the [benchmark settings](../docs/USER_GUIDE.md#calibration-settings).
`reproduce_case.py` selects these settings with `cal_degree="paper"`.
The shallow-state study generates its own calibration with the same adaptive
free-space solver.

The script sets the reduced mass in inverse
femtometers to preserve the precision of the stored inputs. Results for the
analytic neutral method use no calibration. Keep the supplied output separate
when testing other settings.

Run the following commands from the root of a source checkout or an unpacked
source distribution. The inputs are in `data/` and `reproduce_paper/results/shallow_bound_states/`.
The saved numerical results are in `results/`. The scripts write tables and figures to `output/`.
The table and figure
scripts require Matplotlib and pandas. Install them with `python -m pip install ".[paper]"`.

## Results directory

The [results root](results/) holds shared reference data, comparison tables and
inputs for individual figures. For example, `truth.json` contains the free-space
references and `table.csv` summarizes the calibration-based results at three
energies per system.

The two extraction methods use identical filenames for the same channel.
For the neutral Woods–Saxon S wave, compare
[the calibration-based fit](results/calibration_based/ws_Z0_L0_K.json) with
[the calibration-free fit](results/calibration_free/ws_Z0_L0_K.json).
Here `ws` denotes the interaction, `Z0` the charge product and `L0` the partial wave.
Each case has four files. The suffixes `_levels.csv`, `_K.json`, `_curve.csv` and
`_summary.json` identify the retained levels, fitted function, evaluated curve and
fit diagnostics, respectively.

| Subdirectory | Contents |
|---|---|
| [calibration_based/](results/calibration_based/) | Fits to all 40 systems with an auxiliary calibration, including the neutral systems. |
| [calibration_free/](results/calibration_free/) | Calibration-free fits to the 15 neutral systems. |
| [consistency/](results/consistency/) | Two synthetic draws per test system with known answers, summarized in `consistency.csv`. |
| [sensitivity/](results/sensitivity/) | Checks of the fit settings, jackknife search, input precision, energy window and reference convergence. |
| [shallow_bound_states/](results/shallow_bound_states/) | Paired fits at fixed calibration with and without negative levels, and the charged pole-count comparison. |

## Rebuild the tables and figures from the stored results (about a minute)

```bash
python reproduce_paper/make_phase_table.py  # → output/table_phase.tex   (Table 1)
python reproduce_paper/make_table.py        # → output/table_cases.tex   (Table S3; needs pandas)
python reproduce_paper/make_berw_table.py   # → output/table_berw.tex    (Table S6)
python reproduce_paper/make_figures.py      # → output/fig_*.pdf, .png   (Figs. 1-5, S1-S4; needs matplotlib, pandas)
```

| Paper | File | Made by | From |
|---|---|---|---|
| Fig. 1 | `fig_workflow` | `make_figures.py` | (schematic) |
| Fig. 2 | `fig_performance` | `make_figures.py` | `results/fig13.json` |
| Fig. 3 | `fig_calibration` | `make_figures.py` | `results/fig2.json` |
| Fig. 4 | `fig_general_route` | `make_figures.py` | `results/fig13.json` |
| Fig. 5 | `fig_robustness` | `make_figures.py` | `results/table.csv` |
| Fig. S1 | `fig_cv` | `make_figures.py` | `cv_data.py` → `results/cv_ws_Z8_L0.json` |
| Fig. S2 | `fig_band_coverage` | `make_figures.py` | `results/table.csv`, `results/consistency.csv` |
| Fig. S3 | `fig_ere_contamination` | `make_figures.py` | `results/calibration_based/*_levels.csv`, `results/calibration_based/*_curve.csv`, `results/truth.json` |
| Fig. S4 | `fig_shallow` | `make_figures.py` | `results/shallow_bound_states/` spectra and paired results |
| Table 1 | `table_phase.tex` | `make_phase_table.py` | Both sets of fit summaries and `results/truth.json` |
| Sec. S3.3 | Effective parameter count | `effective_parameters.py` | Calibration tables, application levels and selected settings from the 40 calibration-based fit summaries |
| Table S1 | (in the text) | `pole_truncation.py` | closed-form neutral poles → `results/pole_truncation.json` (also the N = 301 refits of Sec. S1) |
| Table S3 | `table_cases.tex` | `make_table.py` | `results/table.csv`, `results/calibration_based/*_levels.csv` |
| Table S4 | (numbers in the text) | `naive_berw.py` | `results/calibration_based/*_K.json`, `results/calibration_based/*_levels.csv` → `results/naive_berw.json` |
| Table S5 (Sec. S6.7) | `results/finite_range.json` | `finite_range.py` | Neutral Woods–Saxon f wave at three ranges, with a 50-digit check at 0.5 fm |
| Table S6 | `table_berw.tex` | `make_berw_table.py` | `results/berw_route.json`, `results/calibration_free/*_levels.csv` |
| Sec. S8, run times | `results/berw_timing.json` | `berw_timing.py` | `data/` |
| Sec. S2, footnote (calibration range) | `results/calibration_range.json` | `calibration_range.py` | `data/calibration/green/` |

## Rerun the fits (hours in total)

The scripts below overwrite the corresponding saved outputs. Use a separate
checkout to preserve the distributed reference files. Figure 4 uses only
`results/fig13.json`. The phase errors compare the extracted and reference
solutions. The phase bands use the extracted function and jackknife samples.
Figure S2 uses all 120 finite-range application comparisons in `table.csv`
and the 120 synthetic comparisons in `consistency.csv`.

1. `reproduce_case.py pot Z L` (pot = ws, gauss or pb; Z = 0, 4 or 8; L = 0-4): reproduces one benchmark fit using the
   stored calibration `data/calibration/L{L}_Z{Z}_R1.0.npz` and the levels `data/levels/{pot}_Z{Z}_L{L}.csv`.
   The script writes the summary, fitted coefficients, curve and per-level table under `results/calibration_based/`.
   Allow about 0.5–2.5 minutes per extraction with `JOBS=5` (the default).
   See [measured timings](../docs/NUMERICS.md#computing-time) for a separate
   comparison of the two methods on identical levels.
   The Gaussian cases use Z = 0 or 8 only. The charged pole sets are read from `tcf_berw/data/poles/`.
2. `truth_data.py` → `results/truth.json`: the exact K and phase shifts (package solvers).
3. `collect.py` → `results/table.csv`: every fit scored against the exact K.
4. `consistency_case.py pot Z L draw` (draw = 0, 1) → `results/consistency/`, then `consistency_collect.py` →
   `results/consistency.csv`: the self-consistency test with synthetic data of known answer.
5. `cv_data.py` → `results/cv_ws_Z8_L0.json` (Fig. S1), `phase_shift_curves.py` → `results/fig13.json`, `fig2_data.py` → `results/fig2.json` (calibration data of Fig. 3),
   `naive_berw.py` → `results/naive_berw.json` (level-by-level BERW, trap contamination ignored).
6. `calibration_range.py` → `results/calibration_range.json` (the calibration-range footnote of Sec. S2).
   The four small-range tables in `data/calibration/green/` contain positive-energy
   levels. Each stores a single strength `lam` chosen to match the free-space
   calibration function at 10 MeV for the reference $R=1$ fm, $\lambda=1$.
   Use these tables for reproduction. Generating a new spectrum with the default
   strength changes the interaction, and the current level solver also retains
   negative energies when present.
7. [Shallow states](#shallow-states) → Fig. S4, low-energy phase shifts, free-space binding energies and cutoff comparison.
8. `berw_route.py` → `results/calibration_free/`, `results/berw_route.json`: the calibration-free method for the 15 neutral
   systems; `berw_timing.py` → `results/berw_timing.json` (wall-clock times from an empty cache).
   The "environment" entry records the processor, operating system, Python version,
   worker count and BLAS thread limit. Each system has one entry per method.

After updating the calibration-based fits and reference data, run
`python reproduce_paper/berw_route.py --refresh-comparison` to refresh
the paired entries in `berw_route.json` without rerunning the neutral fits.
The timing script sets `cal_min_levels=1` for calibration-based runs so that
both methods use the same application levels. Table S3 uses the default
minimum of L + 3 in-window calibration levels per frequency.

The stored fits used Python 3.13 and NumPy 2.4 with OpenBLAS. Rounding can
change the ordering of nearly equal cross-validation scores. Compare K and
the uncertainty bands as well as the selected parameters. See
`tests/test_end_to_end_matrix.py` for examples.

## Sensitivity studies

The [sensitivity tables](results/sensitivity/) accompany the checks in
Secs. S3, S4, S6 and S8. Run these examples from the repository root.

```bash
python scripts/uq_checks/sensitivity.py ws_Z8_L1 large --jobs 5
python scripts/uq_checks/sensitivity.py ws_Z0_L0 ext3_kappa --jobs 5
python scripts/uq_checks/sensitivity.py pb_Z0_L4 jackfull --jobs 5
python scripts/uq_checks/sensitivity.py pb_Z8_L0 reference
python scripts/uq_checks/level_noise.py
```

These scripts write to `uq_checks_out/`. The full-grid jackknife can take
considerably longer than a standard fit because it repeats the entire
parameter search after every omission. See the
[uncertainty checks](../docs/UQ_CHECKS.md) and
[calibration windows](../docs/CAL_WINDOW_STUDY.md) for definitions and
the remaining options.

## Shallow states

Sec. S6.6 and Fig. S4 compare two selections from the same trapped spectrum.
The lowest neutral S-wave branch crosses zero near ω = 4.93 MeV. The positive-only
fit retains its positive part. The matched strength is determined from the full
spectrum before either fit. The independent continuum references enter only
when evaluating the errors.

The two neutral Woods–Saxon cases use depths of 31 and 91 MeV for the S and P
waves. Their case names denote the same charge and partial wave as in the main
benchmarks. The charged Gaussian S wave uses the original interaction and
243 positive levels supplemented by 45 negative levels. The additional results
do not enter the 120 comparisons in Fig. S2.

Run the following commands from the source root with the paper dependencies installed.

```bash
python examples/05_shallow_bound_states.py
python reproduce_paper/make_figures.py
```

The example reads the stored models. Add `--refit --jobs 5` to match the neutral
calibration and repeat the two fits. For each case, `levels.npz` contains the
input energies and frequencies in MeV and a lowest-branch mask. The calibration
table uses inverse fm, as in `CalibrationData`. Each fit JSON includes the grid
indices, the fitted free-space coefficients and all frequency-deletion replicates.
The reference JSON gives the independent binding energies at 16 and 24 fm and
the continuum K at 0.25, 1 and 2 MeV. The positive-only P and charged S fits
have no levels this low, so extrapolation warnings at these energies are expected.

To verify the fits at the recorded grid points, run the replay commands.
The compare and collect commands regenerate the three summary CSV files.
Use a working copy when regenerating data because the scripts replace the
corresponding files in `results/shallow_bound_states/`.

```bash
python reproduce_paper/shallow_bound_states.py replay
python reproduce_paper/shallow_bound_convergence.py replay
python reproduce_paper/shallow_bound_convergence.py compare
python reproduce_paper/shallow_bound_states.py collect
```

To repeat the full grid searches and the reference calculations, use

```bash
python reproduce_paper/shallow_bound_states.py fit --jobs 5
python reproduce_paper/shallow_bound_convergence.py fit --jobs 5
python reproduce_paper/shallow_bound_references.py
python reproduce_paper/shallow_bound_convergence.py compare
python reproduce_paper/shallow_bound_states.py collect
python reproduce_paper/make_figures.py
```

The default cutoff is 151 poles. For the charged check the 45 sets under
`gauss_Z8_L0/poles/` retain those entries and append 150 more. The same sum
is used for calibration and extraction. The comparison exchanges the selected
grid indices between cutoffs and refits the coefficients. At 301 poles the
charged phase-shift improvement reverses after reselection. The binding energy
remains accurate at both cutoffs.

For a fresh calculation of the trapped and calibration levels, first run
`python reproduce_paper/shallow_bound_states.py inputs --jobs 5`. The charged
case reuses the benchmark positive energies. To regenerate the additional
pole sets, run `python reproduce_paper/shallow_bound_convergence.py rebuild-poles --jobs 5`.
This can take considerably longer than the fits. These two steps are optional
when using the supplied data. Small numerical changes may alter the selected
grid point. Evaluate the resulting phase shifts and uncertainties as well.



### Finite calibration ranges (Sec. S6.7)

Run `python reproduce_paper/finite_range.py` from the repository root. The
script uses the same 133 application levels at the first 14 trap frequencies
for all four fits, with fixed strength 1 and the mesh solver. At 1.5 fm the
next frequency has fewer than six calibration levels in the window. Each
retained frequency includes a calibration point above the window. Only the
0.5 fm fit is repeated with extended precision. For Table S5, the gap is
`first_gap_MeV`. Take the maxima of `phase_err_deg` and `rel_err` separately
over the three probes. Numerical errors in
the double-precision calculation can vary across eigensolvers and libraries.
This test is separate from the strength-matched p-wave study in Sec. S2.
