# Benchmark inputs

The files in this directory accompany the [reproduction scripts](../reproduce_paper/README.md).
A new extraction requires a spectrum for one channel and the corresponding system parameters.

| Location | Contents and units |
|---|---|
| `levels/` | Relative energies and trap frequencies in MeV. Filenames identify the interaction (`ws`, `gauss`, `pb`), charge product `Z` and orbital angular momentum `L`. |
| `calibration/` | Separable calibration tables for the indicated `L`, charge product and range `R` in fm. In `CalibrationData`, `omega` and `E` are in inverse fm, and `K_exact` and `U0` are in fm^−(2L+1). |
| `calibration/green/` | Short-range neutral P-wave calibration inputs computed with the Green function for the range study in Supplement S2. |
| [Charged poles](../tcf_berw/data/poles/) | Cached background pole sets for the benchmark masses, charges, partial waves and trap frequencies. The pole sets are included in the installed package. |

The background depends on the trap, reduced mass, charge product and partial wave.
It is reusable across different short-range interactions at fixed background parameters.
For a different system the package computes missing pole sets and caches them locally.
The pole sets supply the subtracted background term. The transferred correction
also requires a calibration, which the package can compute or accept as input.

The benchmark inputs and [saved results](../reproduce_paper/results/) are distributed
with the repository and source archive. Use a clone for the full reproduction workflow.

The supplied calibration tables use 151 poles and a charged shooting limit
of 150 MeV. The separable free-space values use adaptive radial integration.
For a different background prescription, regenerate the calibration with
the same settings as the application.
