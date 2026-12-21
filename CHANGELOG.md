# Release history

## 1.0.0 (2026-12-21)

Initial release for single-channel, two-cluster scattering from harmonic-trap calculations.

### Scattering observables and uncertainty

- Extract the effective-range function and phase shifts for neutral and charged systems.
- Use the analytic BERW function for neutral systems or a calibrated background for either charge sector.
- Select regularization parameters by cross-validation over trap frequencies and estimate uncertainty by jackknife resampling.
- Examine stability under changes in the expansion orders and inspect the contribution of each level.

### Calibration

- Require at least L + 3 in-window calibration levels per trap frequency by default. Set `cal_min_levels=1` to relax this requirement.
- Select calibration degrees per frequency and check the radial integrals at each energy.
- Select the principal calibration settings with `cal_degree="paper"` or specify a fixed final degree.
- Treat window extension as experimental and flag saturation of its covariance amplitude.
- Save calibration settings with the data and check the interaction and pole prescription on reuse.

### Numerical controls

- Select the mesh or Green-function solver and optionally refine neutral calibration levels and corrections at extended precision.
- Check pole-count sensitivity after recalibration and control charged shooting refinement.
- Refine local and nonlocal free-space references to a specified tolerance.

### Data and reproduction

- Validate spectrum inputs and represent missing numerical values as JSON `null`.
- Reproduce the benchmark tables and figures with the supplied spectra, reference values, and scripts.
