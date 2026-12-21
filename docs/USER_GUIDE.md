# tcf-berw user guide

Use this guide to choose input levels, fit settings and accuracy checks for a
new system. For installation and a runnable first example, see the [README](../README.md).
For the full method and its validation, see the
[paper and Supplemental Material](../README.md#paper-and-supplemental-material).

## Why the trap contamination matters

At finite trap frequency the confinement modifies short-range scattering.
For the Woods–Saxon benchmarks (neutral and Z1Z2 = 8, L = 0–4), applying the
quantization condition separately at each level gives median phase errors of
0.02–0.7 degrees and maximum errors of about 5 degrees. Even at 1 MeV, the
phase error can approach one degree. A joint fit across frequencies separates
the trap-dependent terms and reduces typical errors to about 1e-8 degrees.

## Fit trapped levels

Supply one row per trapped level in a CSV file with the following header. Use relative-motion
energies in MeV, remove the center-of-mass contribution and use the same two-cluster threshold
convention at every trap frequency. Retain negative signs for levels below threshold. In the paper
and in these examples, ω is expressed in MeV.

```csv
omega_MeV,E_MeV
```

```python
import tcf_berw as tb

system = tb.System.from_mass(L=1, mass_MeV=938.92, Z1Z2=8)    # reduced mass mu c^2 in MeV, exactly as in your levels
levels = tb.read_levels("levels.csv")
result = tb.fit(levels, system)
E_MeV = [10.0, 20.0, 30.0]   # choose energies within the range of levels used

K = result.free                 # evaluate the fitted expansion directly, without interpolating a table
K(E_MeV)                     # K in fm^-(2L+1): k^(2L+1) cot delta, or its Coulomb-modified form for Z1Z2 != 0
K.band(E_MeV)                # its uncertainty (delete-one-trap-frequency jackknife, choice redone near the full-data choice)
K.phase_deg(E_MeV)           # phase shift; K.phase_band_deg(E_MeV) its uncertainty
K.E_range_MeV                # lowest and highest level used; the expansion interval itself runs from threshold
                             # (or from the lowest bound-state level used) to E_cap; above E_cap K is extrapolated:
                             # tb.ExtrapolationWarning on every call
result.hyper["alerts"]          # levels or trap frequencies dropped (and why: above E_cap, or outside their trap
                             # frequency's calibration levels), untested inputs, a choice at a grid edge, ...
from pathlib import Path
Path("out").mkdir(exist_ok=True)
tb.save_result(result, "out/case")          # out/case_K.json (the function), _curve.csv, _levels.csv, _summary.json
K = tb.load_K("out/case")                # later, without refitting
```

With the optional `plots` extra installed, use `tb.plot_cv(result)` after a full fit.
The quick fit stores unavailable uncertainty values as `null` in JSON and NaN in
numerical arrays.

To compare the raw and extracted phase shifts, restrict the calculation to positive energies and
take phase differences modulo 180°. This comparison estimates the change due to the fit. Measuring
the actual error requires an independent reference.

```python
import numpy as np

rows = result.level_by_level()
positive = rows["E_MeV"] > 0
if positive.any():
    delta = rows["phase_raw_deg"][positive] - rows["phase_free_deg"][positive]
    change = (delta + 90.0) % 180.0 - 90.0
    print("Largest absolute phase change (degrees)", np.max(np.abs(change)))
```

### Before using K from a new interaction

Choose an energy cap within the elastic region and below any K pole
(a phase crossing a multiple of 180 degrees). Compare fits at more than one cap over their shared energy range.
Use `tb.truncation_scan` with `[(15, 6), (20, 7), (25, 9)]` to check stability against increasing the fitted orders.
See [Accuracy and limits](#accuracy-and-limits).

### Two methods: calibration-based and calibration-free

Neutral systems use the analytic BERW function by default. This method requires no auxiliary
spectrum and retains levels without applying a calibration-coverage test. The fit still separates
the free-space contribution from the trap-dependent terms. Charged systems require calibration. For
a neutral system, specify `method="calibration-based"` when supplying calibration options. The shorthand
`cal_degree="paper"` selects this method automatically. Check
`result.hyper["method"]` to identify the method used.

For 15 neutral systems at 10, 20 and 30 MeV, the median relative error in K
was 1.1e-9 for the calibration-free method and 6.2e-10 for the calibrated
method. The uncertainty bands covered 43 and 45 of the 45 comparisons,
respectively, at three times their quoted widths (Supplement Sec. S7).
Omitting the neutral calibration saves a few seconds of preparation. Most
of the time is spent fitting the levels. See [timings](NUMERICS.md#computing-time).

```python
result = tb.fit(levels, tb.System.from_mass(L=0, mass_MeV=469.45))          # neutral default: calibration-free
result = tb.fit(levels, tb.System.from_mass(L=0, mass_MeV=469.45),
             method="calibration-based", cal_min_levels="L+3", cal_degree="auto")
result = tb.fit(levels, tb.System.from_mass(L=0, mass_MeV=469.45, Z1Z2=8))  # charged: calibration-based only
```

### Cost, and a quick fit

A representative full fit takes 0.5-2.5 min with `n_jobs=5` on the paper's systems (6–51 retained trap
frequencies for calibration-based fits and 11–77 for calibration-free fits); more processes help little.
A charged system adds a one-time cost per new trap frequency: its background pole set (5-18 min) and the calibration
levels (runtime depends on the radial convergence checks).  `n_jobs` also runs these one trap frequency per process (measured 2.6x faster at `n_jobs=5` on 10
trap frequencies).  Both are cached on disk and reused by later fits; the neutral calibration-free method requires neither.
For a script with multiple workers, call `fit` under `if __name__ == "__main__":`.
This allows each worker to import the script without starting another fit.
See the [neutral example](../examples/01_quickstart_neutral.py).

```python
tb.estimate(levels, system, n_jobs=5)       # expected minutes, and which trap frequencies are not cached yet
result = tb.fit(levels, system, order="auto")  # quick fit: K(E) central value only, seconds once the caches exist
result.hyper["quick"]                          # order N used (terms a + 2b <= N) and its order sensitivity
tb.fit(levels, system, order="auto", quick_J=0.0)   # noise level of the quick fit (default 1e-10)
```

For each candidate order, the quick method performs a weighted least-squares fit of the terms a + 2b <= N, without priors, cross-validation or
jackknife. `order="auto"` compares distinct bases and picks the order where K changes least from the previous
distinct basis. `order=N` sets the order. `order_sensitivity` is unavailable when only one basis can be fitted. It is
a diagnostic from neighboring bases, not an uncertainty estimate. Use the quick fit for exploratory calculations. Quantitative uncertainty estimates require the full fit.  Before any fit (full or quick) expected to take more than 1 min, `fit()` prints the estimate and
what dominates it (usually uncached pole sets), and a progress line is printed for each pole set and for the
calibration levels while they are computed.  `advice=False` turns off the estimate, `TCF_BERW_ADVICE=0` both.

### Diagnostics

`tb.plot_cv(result)` (and `tb.cv_table(result)`) show the cross-validation profiles -- the lowest
cross-validation chi^2 at each value of the noise level J and of the prior widths A, r, rho, relative to the
minimum -- and K of every jackknife sample (one trap frequency left out) at 10, 20, 30 MeV.  Check for a well-defined minimum. If the minimum lies at the grid boundary, inspect the
profile and test sensitivity to the search range. An isolated jackknife estimate indicates
that one trap frequency has a substantial influence on the result.

### What the levels must be

One channel: one partial wave L (and one total angular momentum where spins couple),
below every other threshold (inelastic channels, breakup), relative-motion energies with the center-of-mass energy
removed.  Individual scattering levels may be omitted if the remaining data adequately constrain the fit.
For spectra with multiple bound states, include each frequency's lowest levels so the package can identify the branches.  The reduced mass must be the one the levels
were computed with. A mismatch can bias K.  The quoted band assumes negligible level errors.
In a [quick-fit sensitivity test](UQ_CHECKS.md#level-precision), independent
relative level errors with standard deviation 1e-10 gave median relative
errors in K from 1.2e-8 to 5.4e-8 for the four S and D waves, and 8.3e-7
for the charged Woods–Saxon G wave. Test the precision of the input levels
by repeating the extraction with more tightly converged energies.

### How many levels and trap frequencies are needed?

At least three trap frequencies must remain after selection. With fewer than five,
some fits inside the jackknife use fewer than three frequencies and the band
is unreliable. Six is the smallest number studied in the paper. Additional low
frequencies help constrain the extrapolation to zero trap strength.

| Question | Setting | Effect |
|---|---|---|
| How is the calibration polynomial selected? | `cal_degree="auto"` | Selects the degree independently at each frequency. This is the standard setting for the principal benchmarks. |
| Which frequencies qualify? | `cal_min_levels` | Requires at least `L+3` levels per calibration window by default. Set `1` to allow a single level. |
| Should a narrow window be extended? | `cal_levels_min` | Experimental, off by default. Requests additional calibration levels before applying the minimum. The application energy cap stays fixed. |
| Which extraction is performed? | Omit `order` | Full fit with cross-validation and jackknife uncertainty. |
| How can I obtain a quick estimate? | `order="auto"` | Selects an exploratory extraction order. No uncertainty band is computed. |

Calibration-based fits use `cal_degree="auto"` by default. For each frequency
the code tests how well a polynomial predicts individual interior levels when
each is omitted in turn. It keeps the two endpoints to test interpolation.
The number of available levels can force a single choice. Inspect the degree
and the number of candidates in `result.hyper["calibration_degrees"]`. The
per-degree mean squared errors are in `result.calibration.fits.cv_scores`,
keyed by frequency in inverse femtometers.

An integer such as `cal_degree=3` (CLI `--cal-degree 3`) fixes the final
degree, including the guard. Each retained frequency needs at least five
points for a cubic. An unsupported degree raises an error.
When reusing a `Calibration`, select the degree in `calibrate` and omit
`cal_degree` in `fit`. With a neutral system, specify `method="calibration-based"`
when passing that calibration.

The principal benchmarks use the calibration-based method with automatic
degrees, `cal_min_levels="L+3"` and no window extension. Use `cal_degree="paper"`
(CLI `--cal-degree paper`) for this combination, including for neutral systems.
It does not supply the benchmark spectrum or select a calibration interaction.
The same minimum applies by default to all calibration-based fits. For example,
a D wave requires five calibration levels per frequency. To accept a single
level, use `cal_min_levels=1` (CLI `--cal-min-levels 1`) with automatic degree
selection. For neutral systems, also specify `method="calibration-based"`
(CLI `--method calibration-based`).

The first calibration level above the final window helps bracket application energies near the upper
boundary. It does not count toward the minimum. A one-level minimum at a single frequency does not
establish that an entire spectrum is sufficient for uncertainty estimation.

If sparse frequencies contribute, compare `cal_min_levels=1` with the default. Check
uncertainty bands as well as central values. In the neutral Woods–Saxon F wave at 30 MeV, the
one-level minimum increased the band by a factor of 87.7 in the calibration-based analysis. See the
calibration-window study.

Estimating the calibration noise floor also requires at least one frequency with
five transfer points, including the extra point. If no frequency has eleven points,
the code uses an upper bound and records an alert. Include lower trap frequencies
or additional calibration levels when possible. An explicit `floor` requires
independent justification.

### Choosing the calibration range

The range of the auxiliary interaction is independent of the range of the application
interaction. The default of 1 fm was used for the 40 principal benchmarks. For a range
comparison, keep the application levels fixed. For example:

```python
cal = tb.SeparableCalibration(R=0.5, lam=1.0)
result = tb.fit(levels, system, method="calibration-based", cal=cal)
```

The default `solver="auto"` uses the trapped Green function for `R < 0.5` fm
and the Lagrange mesh for `R >= 0.5` fm. This fixed choice of initial
solver applies to all partial waves. The package checks the actual pole gaps
afterwards. A warning does not trigger a change of solver or precision.
The package saves pole-gap and subtraction warnings with the calibration data
and includes them in `result.hyper["alerts"]` even when Python warnings are silenced.
These messages describe the calibration table as generated, which can include
frequencies later excluded from a fit.
To check numerical convergence at the same range and strength, compare

```python
mesh = tb.SeparableCalibration(R=0.5, lam=1.0, solver="mesh")
green = tb.SeparableCalibration(R=0.5, lam=1.0, solver="green")
```

Pass each interaction as `cal` in the fit above. Compare the retained trap
frequencies, the levels used for interpolation and the extracted phase shifts
and bands. The mesh can be expensive for very short ranges. The Green-function
solver requires background poles that span the calibration window. The
`resolved_solver` property gives the method selected for a calibration.

The distance of a calibration level from a
background pole depends on the reduced mass, charge, partial wave, trap frequency
and calibration interaction. A small gap amplifies energy errors in the background
function. When generating calibration spectra, the package warns about sensitive
gaps and stops if it cannot resolve a required level. Check the pole accuracy and
repeat with another range or strength. Compare the extracted phase shifts and
bands at common energies. Supplying a saved calibration table bypasses the level
solver, so verify its numerical precision separately.

For higher partial waves, shortening the range can reduce the separation from
a pole enough to affect both the extracted phase shift and its uncertainty.
A converged eigenvalue alone does not guarantee an accurate subtraction.
A jackknife band may miss a numerical bias shared by the calibration levels.

For a **neutral** system, use the following optional precision check on the
calibration-based route (Supplemental Material, Secs. S2.3 and S6.7).

```python
cal = tb.SeparableCalibration(R=0.5, lam=1.0, precision=50)
result = tb.fit(levels, system, method="calibration-based", cal=cal)
```

An integer `precision` of at least 30 requests that many decimal digits for
refining the resolved roots and forming the calibration correction before
rounding. The extra calculation takes time on the first run and has a separate
cache. The initial solver must still resolve each level. Interpolation and
extraction use double precision. The input application energies retain their
original accuracy. Use `CalibrationData.U_corr` to read the saved difference.
Subtracting the rounded arrays again loses precision. The neutral oscillator
formula does not apply to charged systems. For those, check a larger range
or a different strength if pole sensitivity is reported.

To improve coverage at the lowest application energies, use
`cal = tb.match_calibration(levels, system)`.
The same `solver` choices apply to matching. The result uses one strength for
the entire spectrum. To compare solvers after matching, keep the returned
strength fixed when constructing the second calibration. Check the other levels for
proximity to poles. At finite range, combining levels from different strengths
in a single polynomial fit can introduce different trap corrections.
The [numerical notes](NUMERICS.md) describe the separate small-range study.

### Saving and reusing calibration data

After a calibration-based fit, save the calibration separately from the extracted observables.

```python
result.calibration.data.save("calibration.npz")
saved = tb.CalibrationData.load("calibration.npz")
prepared = tb.calibrate(system, saved.omega, data=saved)
result = tb.fit(levels, system, method="calibration-based", calibration=prepared)
```

The saved frequencies are in inverse fm. Tables generated by `calibration_levels`
record the system, pole settings, interaction and precision. Omitting `cal`
uses the recorded interaction. An explicit range or strength must agree with it.
A prepared table includes only the frequencies retained in that calibration.
Regenerate the calibration when changing the background pole prescription.
See [background convergence](NUMERICS.md#background-and-calibration) for older tables.

### Extended calibration windows

**Experimental.** Leave this option off for routine fits. The five extended-window
benchmarks showed no systematic improvement when lower frequencies were available.
A warning and an entry in `result.hyper["alerts"]` indicate when the estimated
amplitude of the extended group reaches its upper grid limit. In that case compare
with an unextended fit before interpreting the uncertainty.

Use `cal_levels_min=n` (CLI `--cal-levels-min n`) to extend a calibration window to the
nth level if necessary. The target must be at least the requested minimum ($L+3$ by default). If the
available levels cannot satisfy the target, a warning identifies the frequency
and the available count. The original window remains subject to `cal_min_levels`.
Application energies remain subject to the original energy cap.

The covariance model treats the common and extended windows as separate groups.
Within each group, the model estimates a correlation length and an amplitude.
Inspect `result.hyper["ell_MeV_ext"]` and `result.hyper["kappa_ext"]` when both groups
are present. The [calibration-window study](CAL_WINDOW_STUDY.md) compares these
options. Including high-frequency levels did not systematically improve the
benchmarks. Check sensitivity to the window before drawing conclusions.

### Truncation orders: `truncation`

The fit uses all terms T_a(t_E) q^b, with q = (omega/omega_max)^2, up to the truncation orders a <= 15,
b <= 6 by default, with Gaussian prior widths A r^a rho^b except for five unregularized terms;
`tb.fit(levels, system, truncation=(a_max, b_max))` (CLI `--truncation A B`) changes them. The result records the orders in `result.hyper["truncation"]`.

**Check the stability of the extraction** at one or two higher orders. For example,
`tb.truncation_scan(levels, system, method="calibration-based", truncations=[(15, 6), (20, 7), (25, 9)], n_jobs=5)`
shares the background and calibration across all three fits. Use the same calibration and level
selection as in the original fit. The CLI option is `--scan 15x6 20x7 25x9`.
For a scan stored in `scan`, use `print(scan.report())` to find the largest shift in K
relative to the larger of the two uncertainty bands. If a shift exceeds one band at any
sampled energy, `scan.converged` is false. Inspect the cross-validation profiles, especially
if the preferred prior widths change. See [Sensitivity studies](UQ_CHECKS.md).

### Fit window

Choose an energy cap within the elastic region and below any pole of the effective-range function in
the interval of interest. The 40 MeV benchmark window was tested for a reduced mass of 938.92 MeV in
energy units. Recheck convergence when the interaction, mass or range of frequencies changes.
Compare extracted observables over the common interval of several fits.

The package retains levels with `|E| <= E_cap_MeV` subject to the coverage rules.
The extraction maps the interval from the lower of zero and the lowest retained
energy to the cap. A calibration spectrum that ends below the cap can further
restrict the usable data. The software does not locate poles of K for you.

### Bound states

The extraction can use the bound-state branch closest to threshold. The energy
expansion then begins at the lowest retained level. Phase shifts are defined
only above threshold. The neutral calibration-free method accepts these levels directly.

When several bound states are present, a single smooth expansion may fail between
branches. For a single channel, levels retain their ordering as the trap tightens,
although a bound branch may move above threshold. If the lowest frequency has
`n + 1` negative levels, the procedure excludes the lowest `n` branches at each
frequency. Supply complete low-lying spectra and a sufficiently weak trap to
resolve the shallowest bound state. Select the energy window below any pole of K.

For the calibration-based method, the default repulsive calibration excludes negative
energies. To choose an attractive calibration that covers the application spectrum, use

```python
cal = tb.match_calibration(levels, system)
result = tb.fit(levels, system, method="calibration-based", cal=cal)
```

At each retained frequency, the calibration spectrum must bracket the application levels used for
interpolation. Matching adjusts the strength at fixed range to improve coverage at the lower
boundary. It does not guarantee that every level passes all selection criteria. Inspect the reported
exclusions, particularly for levels near threshold.

The principal benchmarks use a repulsive calibration. At some frequencies this
excludes low-lying levels, including negative energies. The
[shallow-state example](../examples/05_shallow_bound_states.py)
compares two fits with the same matched calibration. One uses positive energies
alone and the other includes the negative levels. The
[paired results](../reproduce_paper/results/shallow_bound_states/binding_energies.csv)
include the phase-shift errors and the binding energies inferred from the amplitude poles.
Check both sides of threshold when changing the range or strength of the calibration.

### Warnings

Inspect `result.hyper["alerts"]` after each fit for excluded levels, calibration
coverage and grid boundaries. A `tb.TCFBERWWarning` flags conditions such as
untested partial waves or energy caps. Evaluating the fitted function outside
the retained energy range can also issue `tb.ExtrapolationWarning`. The
uncertainty estimate does not establish accuracy outside the expansion interval.

### Caches

Background pole sets and calibration levels are stored per trap frequency in `~/.cache/tcf_berw/poles`
(override with `TCF_BERW_POLE_CACHE`).  Each file is named by a hash of everything it depends on (reduced mass,
omega, L, Z1Z2, solver settings and version; for the calibration also its range, strength and E_cap), so different
systems never overwrite each other and one shared cache serves all your projects.  The background does not depend on
your short-range interaction, so every potential with the same (mu, Z1Z2, L, omega) reuses it.  Writes are atomic,
so parallel fits can share the cache, and an unreadable file is recomputed.  The directory can be copied to another
machine.

### Convergence checks

Inspect `result.hyper["pole_check"]` on the calibrated route. Repeat with a larger
`System.pole_count` (CLI `--pole-count`) or increase `System.shoot_max_MeV`
(CLI `--shoot-max-MeV`) to test charged refinement. For a numerical reference,
use `tb.solvers.free_K(inter, system, energies, tol=1e-9, return_info=True)`.
See [numerical convergence](NUMERICS.md#checking-numerical-convergence).

### Shipped pole sets

`tcf_berw/data/poles/` holds the 306 charged pole sets of the paper's systems (Z1Z2 = 4 and 8,
L = 0-4, every trap frequency of `data/levels/` and `data/calibration/`; 1.1 MB), so the charged examples and the paper cases run from a clone
without the one-time computation.  The package reads them, read-only, after its own cache: from any directories
listed in `TCF_BERW_POLE_DATA` (separated by `:`), then from `tcf_berw/data/poles/` of the installed package.  New
pole sets are always written to the cache, never to these directories.  A file is used only when its name, the hash
of its full key, matches, so a shipped set is never applied to another system.

Command line (parent directories of `--out` are created before the fit):

```
tcf-berw fit levels.csv --L 1 --mass 938.92 --Z1Z2 8 --jobs 5 --out out/case    # full fit
tcf-berw fit levels.csv --L 1 --mass 938.92 --Z1Z2 8 --estimate                 # cost only
tcf-berw fit levels.csv --L 1 --mass 938.92 --Z1Z2 8 --order auto               # quick fit
```

Further options: `--Ecap` (fit window, MeV), `--method calibration-free|calibration-based` (neutral systems
only, see above; `--Rcal`, `--lam`, `--cal-solver`, `--match-cal`, `--cal-min-levels` and `--cal-levels-min` require `--method calibration-based` there), `--Rcal` / `--lam` (calibration range and
strength), `--cal-solver auto|mesh|green` (calibration spectrum solver), `--match-cal` (calibration strength tuned to the levels, for bound states), `--quickJ`, `--no-advice`.

## Generating test data: `tcf_berw.solvers`

The extraction needs only your levels.  To try the method where the answer is known, `tcf_berw.solvers` computes
trapped levels and the exact free-space K for a potential you choose.  It is a utility: nothing in `fit()` or the
calibration imports it (a test enforces this).

* Model potentials: `WoodsSaxon`, `Gaussian` (local), `PereyBuck` (nonlocal); any local `V(r)` via `Local(V=...)`.
* Your own potential as a table: `Tabulated(r_fm, V_MeV)` (local) or `TabulatedNonlocal(r_fm, V_MeV_per_fm)`
  (partial-wave kernel V_L(r, r')).  Tabulate at `potential_mesh(N, r_max)`, the Gauss-Legendre nodes of [0, r_max]:
  the table is then interpolated by the polynomial through the nodes, which converges spectrally (Woods-Saxon on
  [0, 20] fm: 1e-11 relative at N = 100, 1e-15 at N = 160).  Other grids are spline-interpolated (O(h^6)).
  The table is the nuclear part; Coulomb follows from `Z1Z2` (`coulomb="erf"` with `R_coul`, or `"point"`).
  Any other Coulomb form: pass the full Coulomb potential as a function V_C(r) in MeV (r in fm, arrays), for local and
  nonlocal interactions alike; it must reach Z1Z2 e^2 / r at large r (checked at 20 fm), with e^2 =
  `tb.solvers.E2_MEV_FM` (the package's alpha_EM hbar c; a rounded 1.44 is a different potential at this precision):

  ```python
  from scipy.special import erf
  e2 = tb.solvers.E2_MEV_FM                                 # sum-of-Gaussians charge density, Z1Z2 = 8
  V_C = lambda r: 8 * e2 * (0.6 * erf(r / 0.9) + 0.4 * erf(r / 1.6)) / r
  pot = tb.solvers.TabulatedNonlocal(r, V_kernel, coulomb=V_C)    # or Tabulated / Local / Nonlocal / PereyBuck
  ```
  Use a smooth potential. If you supply the potential of a uniformly charged sphere as `V_C`,
  its second derivative jumps at R_c, so the levels converge only as N^-3 in the mesh size (~2e-8 at the mesh cap
  for ω ≈ 1 MeV; `rtol=1e-10` raises a convergence error, but `rtol=1e-7` is attainable), and the exact nonlocal K
  (Nyström on fixed 0.5 fm panels) has an error of ~1e-7 unless R_c is a multiple of 0.5 fm.  `"erf"` at the same rms
  radius, or a sum of Gaussians, converges to 1e-10.  No short-distance regularisation is needed in your potential:
  `"point"` is exact, and the Coulomb term should never be folded into a table.  See `examples/04_custom_coulomb.py`.
  Extend the nuclear potential table to a radius where the remaining tail is negligible.
  Small phase shifts at high L can be sensitive to this cutoff. The `exact-K` command
  reports the sensitivity. All table entries must be finite.
* Nonlocal kernels act on u(r) = r R(r): (V u)(r) = int V_L(r, r') u(r') dr', in MeV/fm.  A kernel written for R(r)
  with measure r'^2 dr' (MeV/fm^3) must be multiplied by r r'.  Any behaviour at the origin is handled: kernels
  vanishing there (~ (r r')^(L+1) for a smooth 3D potential) and kernels finite there (e.g. (r r')^L at L = 0, as in
  some R-matrix inputs) both reproduce levels and K to ~1e-12.  Accuracy needs a smooth kernel (a cusp at r = r'
  limits the level solver itself to ~1e-3) and enough nodes for its narrowest structure (100 nodes on 14 fm: Perey-Buck
  beta = 0.85 fm to 5e-12, beta = 0.2 fm only to 4e-6; N should grow like 1/beta).
* Methods.  Levels: Lagrange-mesh diagonalisation of the trapped Hamiltonian, converged in mesh size and box radius
  (`rtol`, default 1e-10).  Free-space K, one method for every interaction: radial integration with the phase shift
  from the integral identity tan(delta) = B/A, B = 2 mu int F V_sr u dr / W, which has no cancellation at small phase
  shifts, matched just outside the potential (for local potentials, where |V| r^(2L+2) is negligible).  Nonlocal kernels
  (Perey-Buck, tabulated) enter through a Nystrom discretisation of the integral.  Accuracy: <= 1e-12 relative above
  ~2 MeV; near threshold under a Coulomb barrier (charged, L >= 3, E < 2 MeV) 1e-10 to 1e-9.

```python
from tcf_berw.solvers import potential_mesh, Tabulated, level_table, free_K
r = potential_mesh(120, 20.0)
pot = Tabulated(r, my_V_MeV(r))                      # or WoodsSaxon(V0=60.0, R=1.5, a=0.5)
levels = level_table(pot, system, omegas_MeV=np.linspace(1.0, 5.0, 25))
K_true = free_K(pot, system, [10.0, 20.0, 30.0])
```

The same from the command line (`python -m tcf_berw.solvers --help`):

```
python -m tcf_berw.solvers mesh    --N 120 --rmax 20 --out nodes.csv
python -m tcf_berw.solvers levels  --local V.csv --L 0 --mass 469.45 --Z1Z2 8 --omegas 1:5:25 --out levels.csv
python -m tcf_berw.solvers exact-K --local V.csv --L 0 --mass 469.45 --Z1Z2 8 --E 2:38:37 --out K_exact.csv
```

`--local` takes two columns r_fm, V_MeV; `--nonlocal` takes an .npz with arrays `r_fm`, `V_MeV_per_fm`, or three
columns r_fm, rp_fm, V_MeV_per_fm on the full grid.

## Accuracy and limits

On 40 application systems (Woods-Saxon, Gaussian, Perey-Buck; Z1Z2 = 0, 4, 8; L = 0-4) the median relative error
of K at 10, 20 and 30 MeV is 8.9e-10 and the largest 2.1e-7; phase shifts are accurate to approximately 5.1e-7 degrees.
Of 120 comparisons, 117 fall within one band and all within two. The largest
error divided by the band is 1.70 and the median is 0.275. For the synthetic
data the corresponding counts are 111 and 120. Known limits follow.

* The lowest benchmark energy (10 MeV) has fewer constraints. Inspect the jackknife samples with `tb.plot_cv(result)`.
* Few trap frequencies enlarge the band; it stays informative down to the 6-frequency Z1Z2 = 4, L = 4 systems.
* Charged background pole sets are expensive (5-18 min per trap frequency); they are cached (see Caches above).
* Validated for L <= 4, E_cap = 40 MeV, and ω >= 1 MeV.  Smaller trap frequencies are not yet validated: the 151
  background poles are spaced by ~2ω, the highest near 300ω, so E_cap must stay well below 300ω for the sum to
  converge.  The number of poles needed, the number of calibration levels and the radial mesh all grow as
  1/omega, so the one-time computations grow accordingly below ~1 MeV.
* Other partial waves and energy caps require independent convergence checks.
  The `L+3` criterion is optional for calibration-based fits. A larger energy cap
  should be used only within the elastic region and the domain of the expansion.
