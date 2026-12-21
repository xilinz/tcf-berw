# Python API reference

Examples use `import tcf_berw as tb`. The high-level interface accepts MeV and returns
phase shifts in degrees. Check the units for lower-level calibration and solver inputs.
See the [user guide](USER_GUIDE.md) for workflows and [validation](VALIDATION.md) for accuracy.

- [System and files](#system-and-files)
- [Extraction](#extraction)
- [Calibration](#calibration)
- [Results and phase shifts](#results-and-phase-shifts)
- [Diagnostics and truncation](#diagnostics-and-truncation)
- [Warnings](#warnings)
- [Test interactions and solvers](#test-interactions-and-solvers)
- [Command line and environment](#command-line-and-environment)

## System and files

### `tb.System`

[Source](../tcf_berw/system.py)

```text
tb.System(L, M_R, Z1Z2=0.0, E_cap_MeV=40.0, pole_count=151, shoot_max_MeV=150.0)
```

```text
The two-cluster system in one partial wave, and the fit window.

Construct with System.from_mass(L, mass_MeV, Z1Z2=0, E_cap_MeV=40) (reduced mass in MeV), or directly:

L         : int    orbital angular momentum of the partial wave (any L >= 0; validated for L <= 4)
M_R       : float  reduced mass in natural units, M_R = mu c^2 / (hbar c)  [fm^-1]  (e.g. 938.92 MeV -> 4.7582)
Z1Z2      : float  product of the cluster charges (0: neutral); the Coulomb force is Z1Z2 alpha_EM / r at long range
E_cap_MeV : float  fit window: eligible levels with |E| <= E_cap_MeV (relative-motion energy, MeV) are used
                   (validated at 40 MeV with mu c^2 = 938.92 MeV)

pole_count : number of background poles at every frequency (151 by default).
shoot_max_MeV : refine charged poles by shooting up to this energy (default 150 MeV).

Derived (read-only): alpha_c = Z1Z2 alpha_EM; mu = L + 1 (subtraction order of the background pole sum);
q_max (E_cap in Q_E units); scale (response unit).  The expansion variables are in natural units (fm):
Q_E = 2 M_R E = k^2 (fm^-2), Q_om = (M_R omega)^2 (fm^-4), and the response K_raw is in fm^-(2L+1).
Frozen: create a new System to change anything.
```

- `System.from_mass(L, mass_MeV, Z1Z2=0.0, E_cap_MeV=40.0, *, pole_count=151, shoot_max_MeV=150.0)`
  System from the reduced mass mu c^2 in MeV (not the cluster masses), e.g. 469.45 for two nucleon masses.
- `System.alpha_c`
  Coulomb strength Z1Z2 alpha_EM (dimensionless); 0 for neutral systems.
- `System.mu`
  Subtraction order of the background pole sum (L + 1).
- `System.Q_E(E)`
  Energy variable 2 M_R E = k^2 (fm^-2; E in fm^-1).
- `System.Q_om(omega)`
  Trap variable (M_R omega)^2 (fm^-4; omega in fm^-1), proportional to omega^2.
- `System.scale`
  Response unit s = 1: the fitted response is U0 + U_cal in fm^-(2L+1) (kept as an attribute for clarity).
- `System.q_max`
  The energy window E <= E_cap in Q_E units (k^2 at E_cap, fm^-2).

### `tb.read_levels`

[Source](../tcf_berw/io.py)

```text
tb.read_levels(path)
```

```text
Read one trapped level per CSV row with the header omega_MeV,E_MeV.

Supply positive trap frequencies and signed relative-motion energies in MeV.
Additional columns are ignored. The returned arrays can be passed to fit().
```

### `tb.write_levels`

[Source](../tcf_berw/io.py)

```text
tb.write_levels(path, levels)
```

```text
Write {"omega_MeV": ..., "E_MeV": ...} as the CSV that read_levels reads (full float precision).
```

### `tb.save_result`

[Source](../tcf_berw/io.py)

```text
tb.save_result(res, prefix)
```

```text
Save a Result under the path prefix (directories must exist):
  {prefix}_summary.json  L, M_R, Z1Z2, J, hyper (settings, the cross-validated choice, alerts), K / band /
                         posterior sd and phase shift at the probe energies
  {prefix}_curve.csv     400-point grid (lowest level used to E_cap): E_MeV, K_free, band, post_sd, phase_deg
  {prefix}_levels.csv    per level: E_MeV, omega_MeV, K_raw, fit_free, fit_trap, residual
  {prefix}_K.json        the extracted K(E) as a fitted expansion: K = tb.load_K(prefix); K(E_MeV)
Unavailable uncertainties are null in JSON and NaN in memory. Returns the summary dict.
```

### `tb.load_K`

[Source](../tcf_berw/kmodel.py)

```text
tb.load_K(prefix_or_path)
```

```text
FreeK from save_result's {prefix}_K.json (or the path of that file).
```

## Extraction

### `tb.fit`

[Source](../tcf_berw/extract.py)

```text
tb.fit(levels, system: System, *, cal: SeparableCalibration=None, calibration=None, grid=None, n_jobs=1, floor=None, ell_MeV=None, kappa=None, order=None, quick_J=QUICK_J, advice=True, cal_levels_min=None, method=None, truncation=None, cal_min_levels=None, cal_degree=None)
```

```text
Free-space K(E) of one partial wave from trapped levels, with the trap contamination removed.

Parameters
----------
levels      : mapping with arrays omega_MeV (trap frequency in MeV) and E_MeV (relative-motion energy of
              each level, MeV), e.g. tb.read_levels("levels.csv").  All levels of one channel (one L, below other
              thresholds, with the centre-of-mass energy removed). Provide at least three
              distinct trap frequencies after selection. Frequencies equal to relative
              tolerance 1e-9 are merged. Fewer than five frequencies yield an unreliable
              jackknife band. The smallest benchmark used six.
              Use |E| <= system.E_cap_MeV. Only the shallowest bound branch is retained.
              For multiple bound states include all low-lying levels at each frequency.
              A calibration-based extraction requires coverage of the levels used.
              The quoted band assumes negligible errors in the input energies.
system      : System (partial wave, reduced mass, charges, window)
method      : None (default), "calibration-free" or "calibration-based".  How the long-range part of the
              quantization condition is supplied.  A charged system has one method, calibration-based: the
              background pole sum plus the separable calibration.  A neutral system uses the calibration-free
              method by default: the exact BERW function of the trap -- no background, no calibration, no
              calibration error; the trap contamination is still removed by the fit.  The fit reports that
              method="calibration-based" is available (the route used for the main neutral benchmarks).  Calibration inputs (cal, calibration, cal_levels_min, cal_min_levels, cal_degree, floor, ell_MeV, kappa) need the
              calibration-based method; for neutral systems specify method="calibration-based" or use the paper preset.
cal         : SeparableCalibration used to generate the calibration (default: finite-range, R = 1 fm, lam = +1,
              repulsive); tb.match_calibration(levels, system) returns one that covers the lowest levels
calibration : An existing Calibration, e.g. res.calibration or the result of tb.calibrate(...).
              Omit cal_min_levels and cal_levels_min when reusing a calibration.
              Conflicting values raise ValueError. Rebuild the calibration to change either setting.
cal_degree  : "auto" (default) selects each calibration degree by interior cross-validation.
              An integer fixes the final degree. "paper" selects the calibration-based
              method, automatic degrees and a minimum of L+3 levels with no extension.
              Use the corresponding benchmark inputs to reproduce a specific case.
              Omit cal_degree when reusing a calibration.
cal_min_levels : Minimum in-window calibration levels per frequency (default "L+3").
              Use 1 to allow a single level or specify another positive integer.
              A prepared calibration retains its own minimum.
cal_levels_min : Experimental, off by default. Target count for extending the calibration window
              before applying cal_min_levels. If extension fails, the original
              window is tested and a warning is issued. The extra interpolation
              point is excluded from the count. See docs/CAL_WINDOW_STUDY.md.
truncation  : truncation orders (a_max, b_max) of the terms T_a(t_E) q^b (q ~ omega^2) of the expansion; default
              (15, 6). All terms enter the fit. The five seed coefficients have no prior.
              The other coefficients have prior widths A r^a rho^b. Check the stability of K at higher
              orders using tb.truncation_scan, for example with (15, 6), (20, 7) and (25, 9).
              Different orders may select different minima of the cross-validation loss.
              Result.hyper['truncation'] records the value used.
grid        : the grid of (J, log10 A/A_seed, r, rho) searched by the cross-validation (tcf_berw.protocol.fit.Grid;
              default Grid()); a choice on an edge of it is reported in hyper['alerts']
n_jobs      : processes (one BLAS thread each) for the cross-validation and the jackknife of the full fit, and
              for the one-time parts: missing charged pole sets and calibration levels, one trap frequency each.
              The result does not depend on n_jobs
floor, ell_MeV, kappa : override the calibration-error model (diagnostics only; default: from the calibration)
order       : None -> full fit (cross-validated regularization, jackknife band; minutes).  "auto" or an even N -> quick fit
              (truncation a + 2b <= N, central value only, seconds once background and calibration exist;
              see quick_solve)
quick_J     : noise level of the quick fit (relative to median |K_raw|; default 1e-10).
              Levels are weighted by D0 + (quick_J median|K_raw|)^2; 0 keeps the calibration floor alone.
advice      : before a fit (full or quick) expected to take more than 1 min, print the estimate (see estimate())
              and suggestions; progress lines are printed while new pole sets are computed.  Both are silenced by
              advice=False (the estimate) or TCF_BERW_ADVICE=0 (both)

Returns a Result.  Untested inputs (L > 4, E_cap != 40 MeV, extrapolation) produce TCFBERWWarning / alerts, not
errors.  One-time costs for a charged system: background and calibration per new trap frequency (cached).
```

### `tb.estimate`

[Source](../tcf_berw/extract.py)

```text
tb.estimate(levels, system: System, *, n_jobs=1, cal: SeparableCalibration=None, order=None, calibration=None, method=None)
```

```text
Rough cost of fit() before running it; nothing is computed.

levels : the level table (omega_MeV, E_MeV) as for fit();  system : the System;  n_jobs, cal, order, calibration :
as for fit() (a quick fit, order != None, costs seconds after the one-time parts; a given calibration costs nothing,
but its background pole sets are still needed and counted).
Returns a dict:  n_omega, n_levels (in the window), uncached_background (trap frequencies in MeV whose charged
background pole sets are not on disk), uncached_calibration (same for the calibration levels), and the
estimated minutes as (low, high) for background_min, calibration_min, fit_min (the extraction) and total_min.
Calibrated on measured runs with one BLAS thread per process (L = 0-4, Z1Z2 = 2-8, reduced masses
469-750 MeV): charged background 3-8 min per new trap frequency below 2 MeV, 1.5-5 min above (1.6-7.1 min
measured), in parallel n_jobs at a time at 60-100% efficiency but never below the slowest single set (12 sets on
12 processes: 7.1 min); charged calibration 30-50 s per new trap frequency, neutral calibration < 1 s, divided by
~1 + (n_jobs - 1)/2 in parallel (measured 2.6x at n_jobs = 5); the extraction 0.5-2.5 min with n_jobs = 5
(11 to 77 trap frequencies; no further gain beyond ~5 processes), about three times that serial.  Expect a factor
~2 either way.
```

### `tb.prepare`

[Source](../tcf_berw/extract.py)

```text
tb.prepare(levels, system: System, *, cal: SeparableCalibration=None, calibration=None, floor=None, ell_MeV=None, kappa=None, n_jobs=1, cal_levels_min=None, method=None, truncation=None, cal_min_levels=None, cal_degree=None)
```

```text
First half of fit(): background U0 at every level, the calibration (generated on the same trap frequencies
unless given), the response R = K_raw, the calibration-error model and the terms up to the truncation orders (truncation: see fit).  Levels outside the
window, or on trap frequencies without a calibration slice, are dropped and reported in hyper['alerts'].
Arguments as for fit(); n_jobs also runs the one-time parts (missing charged pole sets, calibration levels of new
trap frequencies) one trap frequency per process.  Returns a Problem; solve() or quick_solve() finishes the fit.
With the calibration-free method (the default for a neutral system, see fit) the response is the exact BERW
function instead: no background, no calibration, no calibration error.
```

### `tb.Problem`

[Source](../tcf_berw/extract.py)

```text
The assembled fit problem (returned by prepare, consumed by solve / quick_solve).  Natural units (fm^-1).

system : System;  E, omega : the n levels used and their trap frequencies (fm^-1)
R      : (n,) response K_raw = U0 + U_cal at the levels (fm^-(2L+1); system.scale = 1)
G, D0  : calibration-error model: correlated nuisance G (n x r) and uncorrelated floor D0 (n,), in units of s^2
F      : (n, p) design matrix of the terms T_a(t_E) q^b, terms = list of (a, b), a <= a_max, b <= b_max (truncation, default 15, 6);
         b = 0 columns are the free-space K, b >= 1 the trap contamination (q = omega^2 in scheme units)
g      : rows of the b = 0 terms at the probe energies (10, 20, 30 MeV);  tmap : Q_E -> t_E in [-1, 1]
hyper  : settings determined from the data (see Result.hyper);  calibration : the Calibration used
```


### `tb.solve`

[Source](../tcf_berw/extract.py)

```text
tb.solve(p: Problem, *, grid=None, n_jobs=1)
```

```text
Full fit of a prepared Problem (second half of fit()): cross-validated choice of (J, A, r, rho) on the grid
(default tcf_berw.protocol.fit.Grid()), the regularized fit there, and the jackknife with the choice redone.
n_jobs processes, one BLAS thread each; the result does not depend on n_jobs.  Returns a Result.
```

### `tb.quick_solve`

[Source](../tcf_berw/extract.py)

```text
tb.quick_solve(p: Problem, order='auto', J=1e-10)
```

```text
Quick fit: one weighted least-squares fit on the truncation a + 2b <= N (E^a omega^(2b) terms; b below the number
of trap frequencies), noise level J, the calibration-error nuisance eliminated exactly as in the full fit.  No
regularization, no cross-validation, no jackknife -- the central value only, in seconds.

order="auto": N where K (at 7 energies across the window) changes least from the previous distinct basis.
hyper['quick'] reports order_sensitivity = the larger K change to the neighbouring distinct bases, or None
when there is only one basis. This is a rough indicator, not an uncertainty band.  With fewer than ~12 trap
frequencies the quick fit can be far less accurate than the full fit, whose regularization matters there.
```

## Calibration

### `tb.SeparableCalibration`

[Source](../tcf_berw/calibration.py)

```text
tb.SeparableCalibration(R=1.0, lam=1.0, solver='auto', precision=None)
```

```text
The calibration interaction: separable potential lam |g><g| with g(r) = N_L r^(L+1) exp(-r^2 / 2 R^2),
N_L = (2 mu R^(2L+5))^(-1/2), plus point Coulomb.

R   : float  range of the form factor (fm). The default 1.0 fm was tested for L = 0 to 4.
lam : float  dimensionless strength (default 1.0).
solver : "auto" uses the trapped Green function below 0.5 fm and the Lagrange mesh otherwise.
         Select "mesh" or "green" to compare the two solvers at fixed R and lam. Check the
         separation of calibration levels from background poles at any range.
precision : optional decimal digits (integer >= 30) to refine resolved neutral Gaussian
            calibration levels and evaluate K_exact - U0 before rounding. Both the initial
            spectrum and the subsequent extraction use double precision. Default: no refinement.
```

- `SeparableCalibration.resolved_solver`
  Numerical method used for this calibration spectrum.

### `tb.CalibrationData`

[Source](../tcf_berw/calibration.py)

```text
tb.CalibrationData(E, omega, U0, K_exact, refined_corr=None, precision=None, system=None, interaction=None, alerts=())
```

```text
The calibration's trapped levels, one entry per level (all arrays of equal length, natural units):

E       : level energies (fm^-1)                 omega   : their trap frequencies (fm^-1)
U0      : the background pole sum U0(E, omega)   K_exact : the calibration's exact free-space K at E
U_corr  : K_exact - U0 (property), what the per-frequency fits represent. With extended precision,
          refined_corr stores this difference evaluated before rounding and precision records
          the decimal digits used. Use U_corr to preserve this information.
system, interaction : settings recorded by calibration_levels and preserved by save and load.
alerts : pole-gap and roundoff warnings from the generation of this table.
Older unrefined tables may omit these settings. Their U0 values are checked on reuse.
```

- `CalibrationData.U_corr`
- `CalibrationData.save(path)`
- `CalibrationData.load(path)`

### `tb.Calibration`

[Source](../tcf_berw/calibration.py)

```text
A fitted calibration (returned by calibrate).

system : System;  cal : SeparableCalibration;  data : CalibrationData (the levels used)
fits   : SliceFits -- per trap frequency, the Chebyshev fit of U_corr(E); U_cal(E, omega) evaluates it
slices : CalSlices -- the same slices for the calibration-error model (floor, correlation, amplitude)
dropped_MeV : trap frequencies (MeV) left out for lack of in-window calibration levels (reported by fit)
cal_levels_min : None, or the minimum calibration levels per slice (windows extended above E_cap to reach it)
cal_min_levels : required in-window calibration level count per frequency (default L + 3)
U_cal(E, omega) : U_corr at energies E on trap frequencies omega (both fm^-1, arrays of equal length).
```

- `Calibration.U_cal(E, omega)`
- `Calibration.covers(E, omega)`
- `Calibration.extended_MeV`
  Trap frequencies (MeV) whose calibration window was extended above E_cap (cal_levels_min).

### `tb.calibrate`

[Source](../tcf_berw/calibration.py)

```text
tb.calibrate(system: System, omegas, cal: SeparableCalibration | None=None, data: CalibrationData=None, n_jobs=1, cal_levels_min=None, cal_min_levels=None, cal_degree='auto')
```

```text
Calibration on the trap frequencies `omegas` (fm^-1), generated here or from given levels `data`.

system : System;  omegas : array of trap frequencies in fm^-1 (MeV / 197.3269804);
cal    : SeparableCalibration. Defaults to the saved interaction when available, otherwise R = 1 fm, lam = 1.
data   : CalibrationData from the same interaction, physical system and background pole settings.
n_jobs : processes for the calibration levels of new trap frequencies (one per trap frequency).
Returns a reusable Calibration. Frequencies excluded by the acceptance rule
are recorded in Calibration.dropped_MeV.

cal_min_levels : Required number of in-window calibration levels per frequency.
    None selects "L+3" as in the principal benchmarks. Set 1 to retain
    frequencies with a single level, or specify another positive integer.
cal_levels_min : Experimental, off by default. Target count for window extension, at least as large
    as the required count. If extension fails, the original window is tested
    and a warning is issued. The first available point above the final window
    supports interpolation and is excluded from the count. The application
    energy cap remains fixed.

cal_degree : "auto" selects the degree independently by interior leave-one-level-out
    prediction error. An integer fixes the final degree, including any guard.
    "paper" selects automatic degrees with at least L+3 in-window levels
    and no window extension, as in the principal benchmarks. All modes keep the
    first available point above the final window. Inspect fits.degree_used
    and fits.cv_scores on the returned Calibration for the selected orders.
```

### `tb.calibration_levels`

[Source](../tcf_berw/calibration.py)

```text
tb.calibration_levels(system: System, cal: SeparableCalibration, omegas, n_jobs=1)
```

```text
Trapped levels of the calibration on every trap frequency in `omegas` (fm^-1), with U0 and the exact K.
Returns CalibrationData.  Each trap frequency is cached on disk (see tcf_berw.background) and reused; missing
ones are computed n_jobs at a time (one process per trap frequency).

The mesh solver retains E < max(120 MeV, 1.1 E_cap). The Green-function solver retains
E < 1.1 E_cap. The solver is selected by cal.solver. Both routes check the distance of each generated level from background poles.
Check warnings about small gaps and roundoff in K_cal - U0. An unresolved gap raises ArithmeticError.
```

### `tb.match_calibration`

[Source](../tcf_berw/calibration.py)

```text
tb.match_calibration(levels, system: System, R: float=1.0, lam: float=1.0, margin_MeV=None, lam_min: float=-200.0, verbose: bool=True, *, solver='auto')
```

```text
A calibration whose spectrum covers the application's lowest levels, bound states included.

levels : the application levels, as for fit() ({"omega_MeV", "E_MeV"});  system : System
R, lam : range (fm) and starting strength of the separable calibration (default: the default calibration)
margin_MeV : how far below the application's lowest level the calibration's lowest level is placed when lam is
             tuned (default 0.1 MeV + 2% of |E|);  lam_min : most attractive strength tried
solver : "auto", "mesh" or "green", as in SeparableCalibration.
Returns a SeparableCalibration to pass as fit(..., cal=...).

On each trap frequency the level fit() would use lowest (within |E| <= E_cap; of several levels below threshold
the shallowest) must lie inside the calibration's coverage, which starts at the calibration's lowest level.  If
SeparableCalibration(R, lam) already reaches below it on every trap frequency it is returned unchanged; otherwise
lam is lowered (made more attractive) to reach the targets including the requested margins. The mesh
route rounds towards attraction to three significant digits. The Green-function solver inverts the secular
equation at the target energies, retains full strength precision and checks the lowest level on each
frequency. Matching can fail if a common strength cannot cover the spectrum within the energy window.
Verify the remaining levels and their separation from poles with calibration_levels().
```

## Results and phase shifts

### `tb.Result`

[Source](../tcf_berw/extract.py)

```text
What fit() returns.  K in fm^-(2L+1), energies in MeV, phase shifts in degrees.

Use:  res.K_free(E), res.band(E), res.phase_deg(E), res.free.phase_band_deg(E) at any E (MeV; outside the
fitted window with a warning), res.level_by_level(), res.benchmark(K_true), tb.save_result(res, prefix).

Attributes
----------
system      : the System
free        : FreeK -- the extracted K(E) as a fitted expansion (evaluate, band, phase, save; tcf_berw.kmodel)
J           : noise level chosen (relative to the median |K_raw|); quick fit: the fixed value used
probes_MeV  : (10, 20, 30) MeV;  K_probe, band_probe : K and its uncertainty there (band = delete-one-trap-frequency
              jackknife, choice redone near the full-data choice);  post_probe : posterior sd of the regularized fit (a diagnostic,
              not part of the band).  NaN uncertainty for a quick fit
levels      : per level used (arrays): E_MeV, omega_MeV, K_raw (= U0 + U_corr, what the level implies if the trap
              contamination is ignored), fit_free (fitted free-space part), fit_trap (fitted contamination),
              residual (K_raw - fit)
curve       : 400-point grid from the lowest level used to E_cap: E_MeV, K_free, band, post_sd
hyper       : settings determined from the data, and notes --
              floor           uncorrelated floor of the calibration error (relative)
              ell_MeV, kappa  correlation length (MeV) and amplitude of the calibration-error nuisance
              ell_MeV_ext, kappa_ext  the same for the calibration slices extended by cal_levels_min (present only
                              then): those slices have their own energy interval, so their calibration errors get
                              their own (ell, kappa) and are not correlated with the common-window slices
              nuisance_rank   number of nuisance directions;  n_levels, n_slices: levels and trap frequencies used
              t_range         Q_E interval mapped onto the Chebyshev variable t_E in [-1, 1] (from threshold, or from the lowest bound-state level
                              used, to E_cap)
              truncation      truncation orders (a_max, b_max) of the terms T_a(t_E) q^b
              J, A, A_step, r, rho  the cross-validated choice: noise level, prior widths sigma_ab = A r^a rho^b
                              (A_step = log10(A / A_seed) on the grid), with cv_loss, n_cv_evals, on_edge
              n_reselected    jackknife replicates whose re-chosen (J, A, r, rho) differs from the full-data choice
              alerts          list of notes: dropped levels or trap frequencies, untested inputs, edge choices
              quick           (quick fit only) order N, orders_scanned, J, order_sensitivity
selection   : the full fit's Selection (choice, evaluated grid points, replicates; tcf_berw.protocol.fit); None for
              a quick fit.  tb.cv_table(res) / tb.plot_cv(res) show it
calibration : the Calibration used (reuse it: fit(..., calibration=res.calibration)); None with the calibration-free method
```

- `Result.K_free(E_MeV)`
  Extracted free-space K(E), fm^-(2L+1), evaluated at energies E in MeV.
- `Result.band(E_MeV)`
  Quoted uncertainty of K(E): the delete-one-trap-frequency jackknife (choice redone near the full-data choice).
- `Result.phase_deg(E_MeV, K=None)`
- `Result.level_by_level()`
  The level-by-level BERW analysis, i.e. with the trap contamination ignored: at every level used, its raw K (U0 + U_corr) and the phase shift (deg) that K would imply, next to the extracted free-space values. The difference is the trap contamination this fit removes.
- `Result.benchmark(K_true_probe)`
  Truth at the probe energies (fm^-(2L+1)) -> relative error, error/band, phase error (deg).

### `tb.FreeK`

[Source](../tcf_berw/kmodel.py)

```text
The extracted free-space K(E) (Result.free, or tb.load_K(prefix)).  Energies in MeV, K in fm^-(2L+1).

Methods (E: scalar or array, MeV)
---------------------------------
K(E)                   K(E): the series runs from min(0, lowest level used) to E_cap (t_range); below threshold
                       it is K continued to E < 0 (the phase shift is not defined there); where no level constrains it (below
                       the lowest or above the highest level used) and above E_cap an ExtrapolationWarning
band(E)                quoted uncertainty: delete-one-trap-frequency jackknife of the procedure (NaN for a quick fit)
post_sd(E)             posterior sd of the regularized fit at the choice (a diagnostic, not part of the band)
replicates(E)          K of every jackknife replicate (n_omega, len(E))
phase_deg(E, K=None)   phase shift in degrees (Coulomb-modified for Z1Z2 != 0; NaN for E <= 0)
phase_band_deg(E)      phase-shift uncertainty (degrees), by symmetric variation of K by band(E)
save(path)             JSON; load with tb.load_K(path)

Stored fields: system; a (Chebyshev orders of the free-space terms); t_range (Q_E interval mapped to t in
[-1, 1]); E_range_MeV (lowest and highest level used); scale; c, C (coefficients and their posterior covariance at
the choice); cj (coefficients of the delete-one-trap-frequency replicates); quick (True for a quick fit).
```

- `FreeK.K(E_MeV)`
- `FreeK.replicates(E_MeV)`
- `FreeK.band(E_MeV)`
- `FreeK.post_sd(E_MeV)`
- `FreeK.phase_deg(E_MeV, K=None)`
- `FreeK.phase_band_deg(E_MeV)`
  Phase-shift uncertainty (deg) from half the phase difference at K + band and K - band.
- `FreeK.to_dict()`
- `FreeK.from_dict(d)`
- `FreeK.save(path)`

### `tb.delta_from_K`

[Source](../tcf_berw/kfunc.py)

```text
tb.delta_from_K(K, E_nat, L, M_R, alpha_c=0.0)
```

```text
Invert the (Coulomb-modified) effective-range function K -> delta [rad].

Exact inverse of the forward relation used by ws_free_space_K /
separable_free_K.FreeSpaceSolver, so it matches the extractor's fitted K:

  neutral (alpha_c == 0):  K = k^{2L+1} cot(delta)
  charged (alpha_c != 0):  K = C_L(eta)^2 [(2L+1)!!]^2 k^{2L+1} cot(delta)
                               + k^{2L+1} 2 eta v_L Re[h(eta)]
    eta   = alpha_c * M_R / k         (Sommerfeld parameter, alpha_c=Z1Z2 alpha_EM)
    v_L   = prod_{j=1..L} (1 + eta^2/j^2)
    C_L   = mpmath Coulomb C_L(eta)

Returns delta in radians on (0, pi) via arctan2(1, cot).  Verified to
reproduce the exact free-space delta to ~1e-14 deg for L=0..4, Z1Z2=0,8.
```

## Diagnostics and truncation

### `tb.cv_table`

[Source](../tcf_berw/diagnostics.py)

```text
tb.cv_table(res)
```

```text
The cross-validated choice of a full fit:
profiles   {name: (values, relative loss)} for J, A_step (= log10 A/A_seed), r, rho: the lowest loss over the
           evaluated keys at each grid value divided by the overall minimum (NaN where none was evaluated)
choice     {J, A, A_step, r, rho, cv_loss, on_edge}
replicates per trap frequency (MeV): its re-chosen (J, A_step, r, rho) and K at the probes (fm^-(2L+1))
n_evals, n_reselected
```

### `tb.plot_cv`

[Source](../tcf_berw/diagnostics.py)

```text
tb.plot_cv(res, K_exact=None)
```

```text
Four cross-validation profiles (relative loss against J, log10 A/A_seed, r, rho; the choice marked) and the
jackknife replicates' K at the probe energies relative to K, with the band (and the exact K if K_exact, at
res.probes_MeV, is given).  Returns the matplotlib Figure.
```

### `tb.truncation_scan`

[Source](../tcf_berw/scan.py)

```text
tb.truncation_scan(levels, system, truncations=((15, 6), (20, 7), (25, 9)), *, reference=0, n_jobs=1, grid=None, **prepare_kwargs)
```

```text
Repeat the full fit on several truncations and compare.

levels, system : as for fit()
truncations       : any sequence of (a_max, b_max); default ((15, 6), (20, 7), (25, 9)).  Larger truncations cost more

reference      : index into truncations of the truncation the others are compared with (default the first)
n_jobs, grid   : as for fit();  prepare_kwargs: the other arguments of fit() that set up the problem (cal,
                 calibration, method, cal_levels_min, cal_min_levels, floor, ell_MeV, kappa)
Returns a TruncationScan.  The comparison runs over N_E energies across the fitted window, in units of the larger of
the two bands (reference and truncation); a truncation that moves K by more than one band anywhere is reported in
.alerts and with a TCFBERWWarning.
```

### `tb.TruncationScan`

[Source](../tcf_berw/scan.py)

```text
Result of truncation_scan.
truncations  : the (a_max, b_max) scanned;  reference : index of the reference truncation;  results : one Result each
E_MeV     : energies of the comparison (N_E across the fitted window, plus the probe energies inside it)
K, band   : (n_truncations, n_E) K and band at E_MeV
shift     : (n_truncations, n_E) |K - K_ref| / max(band_ref, band): the change of K in units of the larger of the two
            bands;  max_shift : its maximum over E per truncation
converged : every truncation within one band everywhere;  alerts : the truncations that are not
```

- `TruncationScan.table()`
  One dict per truncation: truncation, n_terms, J, A_step, r, rho, K and band at the probes, max_shift (bands).
- `TruncationScan.report()`
  The table as text.

## Warnings

### `tb.TCFBERWWarning`

[Source](../tcf_berw/alerts.py)

```text
An input or request outside the validated range: the calculation proceeds; check the result.
```


### `tb.ExtrapolationWarning`

[Source](../tcf_berw/alerts.py)

```text
K(E) requested outside the energies of the levels used: extrapolated, not covered by the band.
```


## Test interactions and solvers

### `tb.solvers.E2_MEV_FM`

Coulomb coupling in MeV fm.

### `tb.solvers.potential_mesh`

[Source](../tcf_berw/solvers/interactions.py)

```text
tb.solvers.potential_mesh(N, r_max)
```

```text
The recommended table nodes: N Gauss-Legendre points on [0, r_max] fm (the Lagrange-mesh nodes of that interval).

A potential tabulated here is interpolated by the polynomial through the nodes, which converges spectrally for a
smooth potential (Woods-Saxon on [0, 20] fm: 1e-11 relative at N = 100, 1e-15 at N = 160), so the table limits
neither the trapped levels nor the free-space K.  Choose r_max where the nuclear interaction is negligible.
```

### `tb.solvers.Local`

[Source](../tcf_berw/solvers/interactions.py)

```text
tb.solvers.Local(V, coulomb='erf', R_coul=1.5, name='local')
```

```text
Local potential V(r) [MeV] (r in fm; V called with arrays).

Coulomb (added from system.Z1Z2): coulomb="erf" (Gaussian charge, rms radius of a uniform sphere of radius R_coul
in fm; default), "point", or your own function V_C(r) -> MeV (r in fm, called with arrays), the full Coulomb
potential of the system, e.g. for a sum-of-Gaussians charge density (weights w_k summing to 1, widths b_k in fm)
    e2 = tb.solvers.E2_MEV_FM          # alpha_EM hbar c as used by the package (1.4399645 MeV fm)
    V_C = lambda r: Z1Z2 * e2 * (0.6 * erf(r / 0.9) + 0.4 * erf(r / 1.6)) / r      # scipy.special.erf
It must reach Z1Z2 e2 / r at large r to 1e-8 (checked at 20 fm, warned about otherwise: a rounded e2 such as 1.44
is a different potential at the precision of the benchmarks); R_coul is then unused.
Use a smooth potential. Supplying the potential of a uniformly charged sphere as V_C reduces accuracy.
Its second derivative jumps at the radius R_c, so (i) the trapped levels converge only as N^-3 in the mesh size,
to ~2e-8 at the mesh cap for omega ~ 1 MeV (rtol=1e-10 raises a convergence error, but rtol=1e-7 is attainable), and
(ii) the exact nonlocal K (Nystrom on fixed 0.5 fm panels) has an error of ~1e-7 unless R_c is a multiple of 0.5 fm
(the local K, integrated adaptively, is unaffected).  "erf" at the same rms radius, or a sum of Gaussians as
above, converges to 1e-10.
```


### `tb.solvers.Tabulated`

[Source](../tcf_berw/solvers/interactions.py)

```text
tb.solvers.Tabulated(r_fm, V_MeV, coulomb='erf', R_coul=1.5, name='tabulated local', tail_tol_MeV=1e-10)
```

```text
Local potential given on mesh points r_fm [fm] -> V_MeV [MeV], as a Local interaction; zero beyond the table.

Recommended: r_fm = potential_mesh(N, r_max) (Gauss-Legendre nodes, detected automatically), interpolated by the
polynomial through the nodes -- spectral accuracy for a smooth potential.  Any other increasing grid is interpolated
by a quintic spline, accurate to O(h^6) (a cubic spline's third-derivative jumps would stall the Lagrange-mesh
convergence).  The table must reach r where the nuclear interaction is negligible (|V(r_max)| <= tail_tol_MeV): small phase
shifts are sensitive to the tail (Woods-Saxon, L = 4: cutting at 14 fm, where V ~ 1e-9 MeV, changes K by 1e-5;
at 20 fm by < 1e-9).  The exact-K command reports this sensitivity.  It holds
the nuclear part only: the Coulomb force follows from System.Z1Z2 with the chosen short-range form ('erf' of
radius R_coul, or 'point') or, for any other form, coulomb=V_C with V_C(r) -> MeV the full Coulomb potential
(see Local).  Do not put the Coulomb potential into the table: its 1/r singularity interpolates poorly.
```

### `tb.solvers.Nonlocal`

[Source](../tcf_berw/solvers/interactions.py)

```text
tb.solvers.Nonlocal(kernel, r_max, coulomb='erf', R_coul=1.5, name='nonlocal')
```

```text
Nonlocal potential in one partial wave: the radial kernel V_L(r, r') [MeV/fm] (r, r' in fm; broadcasts),
acting as (V u)(r) = int_0^r_max V_L(r, r') u(r') dr', and zero for r or r' > r_max.  The same kernel feeds the
trapped levels (Lagrange mesh) and the exact free-space K (Nystrom).

Coulomb (added from system.Z1Z2): coulomb="erf" (Gaussian charge, rms radius of a uniform sphere of radius R_coul
in fm; default), "point", or your own function V_C(r) -> MeV (r in fm, called with arrays), the full Coulomb
potential of the system, e.g. for a sum-of-Gaussians charge density (weights w_k summing to 1, widths b_k in fm)
    e2 = tb.solvers.E2_MEV_FM          # alpha_EM hbar c as used by the package (1.4399645 MeV fm)
    V_C = lambda r: Z1Z2 * e2 * (0.6 * erf(r / 0.9) + 0.4 * erf(r / 1.6)) / r      # scipy.special.erf
It must reach Z1Z2 e2 / r at large r to 1e-8 (checked at 20 fm, warned about otherwise: a rounded e2 such as 1.44
is a different potential at the precision of the benchmarks); R_coul is then unused.
Use a smooth potential. Supplying the potential of a uniformly charged sphere as V_C reduces accuracy.
Its second derivative jumps at the radius R_c, so (i) the trapped levels converge only as N^-3 in the mesh size,
to ~2e-8 at the mesh cap for omega ~ 1 MeV (rtol=1e-10 raises a convergence error, but rtol=1e-7 is attainable), and
(ii) the exact nonlocal K (Nystrom on fixed 0.5 fm panels) has an error of ~1e-7 unless R_c is a multiple of 0.5 fm
(the local K, integrated adaptively, is unaffected).  "erf" at the same rms radius, or a sum of Gaussians as
above, converges to 1e-10.
```


### `tb.solvers.TabulatedNonlocal`

[Source](../tcf_berw/solvers/interactions.py)

```text
tb.solvers.TabulatedNonlocal(r_fm, V_MeV_per_fm, coulomb='erf', R_coul=1.5, name='tabulated nonlocal', tail_tol=1e-10)
```

```text
Nonlocal kernel given on a grid: V_MeV_per_fm[i, j] = V_L(r_i, r_j) [MeV/fm] for the partial wave of the System.

Recommended: r_fm = potential_mesh(N, r_max) (detected automatically), interpolated by the tensor-product
polynomial through the nodes -- spectral accuracy (Perey-Buck on [0, 14] fm: 4e-13 relative at N = 80).  Any other
increasing grid uses a bivariate quintic spline.  The table is symmetrised (a Hermitian potential has
V_L(r, r') = V_L(r', r); both interpolants preserve the symmetry) and the kernel is zero outside [0, r_max]; the
last row and column must be negligible: max |V| there <= tail_tol * max |V| (see Tabulated on tail sensitivity).
Free-space K: Nystrom solution with the phase shift from the integral identity (as for Perey-Buck); trapped
levels: the package's Lagrange-mesh solver with the interpolated kernel.

Any behaviour at the origin is handled: kernels vanishing there (like (r r')^(L+1) for a smooth 3D potential,
e.g. Perey-Buck, or (r r')^L for L >= 1) are interpolated as V / (s(r) s(r')) with s = r / (r + 1 fm), kernels
finite at the origin (e.g. (r r')^L at L = 0) directly; both reproduce levels and K to ~1e-12 for L = 0-4
(tests/test_tabulated.py).  Accuracy requires (i) a smooth kernel -- a cusp at
r = r' or a kink limits the Lagrange mesh itself (1e-3 for exp(-|r - r'|/0.5 fm)); (ii) enough nodes for its
narrowest structure -- 100 nodes on 14 fm resolve Perey-Buck with beta = 0.85 fm to 5e-12 but beta = 0.2 fm only
to 4e-6 (N should grow like 1/beta); (iii) a kernel negligible at r_max (tail_tol).
Coulomb: coulomb="erf" / "point" / a function V_C(r) -> MeV, as for Local; it is added as a local term.
```

### `tb.solvers.WoodsSaxon`

[Source](../tcf_berw/solvers/interactions.py)

```text
tb.solvers.WoodsSaxon(V0=60.0, R=1.5, a=0.5, coulomb='erf', R_coul=1.5)
```

```text
Local Woods-Saxon V(r) = -V0 / (1 + exp((r - R) / a)): V0 in MeV, R and a in fm (a Local; coulomb as there).
```

### `tb.solvers.Gaussian`

[Source](../tcf_berw/solvers/interactions.py)

```text
tb.solvers.Gaussian(V0=65.0, R_G=1.5, coulomb='erf', R_coul=1.5)
```

```text
Local Gaussian V(r) = -V0 exp(-(r / R_G)^2): V0 in MeV, R_G in fm (a Local; coulomb as there).
```

### `tb.solvers.PereyBuck`

[Source](../tcf_berw/solvers/interactions.py)

```text
tb.solvers.PereyBuck(V0=71.0, R=1.5, a=0.5, beta=0.85, coulomb='erf', R_coul=1.5)
```

```text
Perey-Buck nonlocal Woods-Saxon: V(r, r') = U_WS((r + r')/2) exp(-|r - r'|^2 / beta^2) / (pi^1.5 beta^3).

Coulomb (added from system.Z1Z2): coulomb="erf" (Gaussian charge, rms radius of a uniform sphere of radius R_coul
in fm; default), "point", or your own function V_C(r) -> MeV (r in fm, called with arrays), the full Coulomb
potential of the system, e.g. for a sum-of-Gaussians charge density (weights w_k summing to 1, widths b_k in fm)
    e2 = tb.solvers.E2_MEV_FM          # alpha_EM hbar c as used by the package (1.4399645 MeV fm)
    V_C = lambda r: Z1Z2 * e2 * (0.6 * erf(r / 0.9) + 0.4 * erf(r / 1.6)) / r      # scipy.special.erf
It must reach Z1Z2 e2 / r at large r to 1e-8 (checked at 20 fm, warned about otherwise: a rounded e2 such as 1.44
is a different potential at the precision of the benchmarks); R_coul is then unused.
Use a smooth potential. Supplying the potential of a uniformly charged sphere as V_C reduces accuracy.
Its second derivative jumps at the radius R_c, so (i) the trapped levels converge only as N^-3 in the mesh size,
to ~2e-8 at the mesh cap for omega ~ 1 MeV (rtol=1e-10 raises a convergence error, but rtol=1e-7 is attainable), and
(ii) the exact nonlocal K (Nystrom on fixed 0.5 fm panels) has an error of ~1e-7 unless R_c is a multiple of 0.5 fm
(the local K, integrated adaptively, is unaffected).  "erf" at the same rms radius, or a sum of Gaussians as
above, converges to 1e-10.
```


### `tb.solvers.Separable`

[Source](../tcf_berw/solvers/interactions.py)

```text
tb.solvers.Separable(R=1.0, lam=1.0)
```

```text
Separable Gaussian form factor of range R and strength lam, point Coulomb: the calibration interaction.
```


### `tb.solvers.trapped_levels`

[Source](../tcf_berw/solvers/levels.py)

```text
tb.solvers.trapped_levels(inter, system, omega_MeV, E_max_MeV=None, num_states=None, rtol=1e-10)
```

```text
Trapped levels of interaction `inter` in the harmonic trap omega = omega_MeV (MeV).

inter     : WoodsSaxon, Gaussian, Local, Tabulated (local) or PereyBuck, Nonlocal, TabulatedNonlocal, Separable
system    : System (L, reduced mass, Z1Z2: the Coulomb force is added from Z1Z2 with inter.coulomb / R_coul)
E_max_MeV : keep levels E < E_max (default system.E_cap_MeV), bound states (E < 0) included;  num_states: states certified (default: all
            oscillator levels below E_max plus a margin);  rtol: relative convergence in mesh size and box radius
Returns the sorted level energies (relative motion, MeV).  Lagrange-mesh diagonalisation; raises if unconverged.
```

### `tb.solvers.level_table`

[Source](../tcf_berw/solvers/levels.py)

```text
tb.solvers.level_table(inter, system, omegas_MeV, E_max_MeV=None, num_states=None, rtol=1e-10)
```

```text
Levels on every trap frequency in omegas_MeV (MeV) -> {"omega_MeV": array, "E_MeV": array}, the table fit()
takes (write it with tb.write_levels).  Other arguments as for trapped_levels.
```

### `tb.solvers.free_K`

[Source](../tcf_berw/solvers/free.py)

```text
tb.solvers.free_K(inter, system, E_MeV, *, tol=None, max_steps=5, max_nodes=2048, return_info=False)
```

```text
Exact free-space K of interaction `inter` at energies E_MeV (MeV, > 0), in fm^-(2L+1) -- the quantity fit()
extracts (neutral k^(2L+1) cot(delta), charged the Coulomb-modified K).  Local and nonlocal interactions: radial
integration with the phase shift from the integral identity (module docstring); Separable: adaptive Green function integration.

Specify tol to check relative changes in K across all requested energies as the local
matching radius or nonlocal quadrature is refined. Perey-Buck also tests a larger
domain. A supplied Nonlocal kernel has fixed support. Separable uses its own
range-scaled convergence metric. max_steps limits refinements and max_nodes limits
the nonlocal grid. Failure raises ArithmeticError. With tol specified, return_info=True
returns (K, diagnostics). With tol=None, use the standard reference settings.
```

## Command line and environment

Run `tcf-berw fit --help` and `python -m tcf_berw.solvers --help` for all options.
Set `TCF_BERW_POLE_CACHE` to select the [cache directory](USER_GUIDE.md#caches).
Set `TCF_BERW_ADVICE=0` to suppress cost estimates and progress messages.
