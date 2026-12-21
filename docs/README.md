# Documentation

| Task | Starting point |
|---|---|
| Install the package and run a neutral example | [Quickstart](../README.md#quickstart) |
| Fit a new spectrum, select the window or diagnose a warning | [User guide](USER_GUIDE.md) |
| Look up a function, input unit or return value | [Python API](API_REFERENCE.md) |
| Interpret the uncertainty band | [Statistics in plain language](STATISTICS_IN_PLAIN_LANGUAGE.md) |
| Implement the extraction independently | [Procedure](PROCEDURE.md) and [numerical methods](NUMERICS.md) |
| Assess high-frequency data | [Calibration windows](CAL_WINDOW_STUDY.md) |
| Continue the charged effective-range function below threshold | [Derivation](BELOW_THRESHOLD_CHARGED_ERE.md) |
| Check the benchmarks and sensitivity to fit choices | [Validation](VALIDATION.md) and [uncertainty studies](UQ_CHECKS.md) |
| Reproduce a figure or table | [Reproduction guide](../reproduce_paper/README.md) and [data guide](../data/README.md) |

The [paper and Supplemental Material](../README.md#paper-and-supplemental-material)
give the physical derivation. To reproduce the main benchmarks, use the calibration-based
method with `cal_min_levels="L+3"` for both neutral and charged systems.
