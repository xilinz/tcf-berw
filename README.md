# tcf-berw

`tcf-berw` extracts free-space scattering observables from harmonic-trap calculations for neutral
and charged two-cluster systems. For a single elastic channel, it uses energy levels at several trap
frequencies to determine the effective-range function and phase shifts, with uncertainty estimates.
The fit separates the free-space contribution from changes in the short-range interaction induced by
the trap.

**Scope of this release.** Use this package for high-precision, single-channel benchmarks
with several levels at each of many trap frequencies. The uncertainty bands assume negligible
errors in the input energies. Do not use this release to infer phase shifts or their uncertainties
from sparse or noisy many-body spectra, including ground-state-only data. This restriction
applies to both neutral and charged systems.

## Install

Requires Python 3.10 or later and SciPy 1.15 or later.

```bash
git clone https://github.com/xilinz/tcf-berw.git
cd tcf-berw
python -m pip install .
```

For the full test suite and paper reproduction, install the optional dependencies.
Use `".[paper]"` alone if you only need the plotting and table scripts.

```bash
python -m pip install ".[paper,dev]"
```

For conda, run these commands from the checkout.

```bash
conda env create -f environment.yml
conda activate tcf-berw
python -m pip install . --no-deps
```

For an editable installation and instructions for reporting problems, see
[Contributing](CONTRIBUTING.md).

## Quickstart

Run the neutral example from the repository root. It generates trapped levels,
fits them, and compares the extracted result with a free-space calculation.

Allow a few minutes for the full neutral example, which uses five worker processes. It writes the
input spectrum to `levels_ws_L0.csv` and saves the fit in four files with the prefix `ws_L0`.
Running it again replaces these files. The example uses one BLAS thread when generating
the spectrum. Small changes in eigenvalues across numerical libraries can affect
the cross-validation choice and jackknife band even when phase shifts agree closely.

```bash
python examples/01_quickstart_neutral.py
```

The example compares the extracted phase shifts with an independent free-space calculation at 10, 20
and 30 MeV. The column `error/band` gives the absolute error in the effective-range function divided
by its jackknife uncertainty.

For a shorter calculation, use the neutral spectrum supplied with the repository.

```python
import tcf_berw as tb

system = tb.System.from_mass(L=0, mass_MeV=938.92)
levels = tb.read_levels("data/levels/ws_Z0_L0.csv")
result = tb.fit(levels, system, method="calibration-free", order="auto")
print(result.free.phase_deg([10., 20., 30.]))
```

This exploratory fit gives approximately 110.25°, 92.33° and 81.78°. Omit `order="auto"` for a full
fit with uncertainty estimates. For your own data, set the partial wave, reduced mass and charge
product to those used to compute the spectrum.

The benchmarks cover partial waves from `L=0` through `L=4`. For a new
interaction, check stability against the energy window and truncation orders.
Charged fits can require a one-time calculation of pole sets for systems and
trap frequencies outside the shipped cache.

## Documentation and examples

- [Documentation index](docs/README.md) and [validation guide](docs/VALIDATION.md)
  with links between the equations, implementation, and tests.
- [User guide](docs/USER_GUIDE.md) for input requirements, charged and neutral
  fits, fit diagnostics, bound states, the CLI, caches, and generating test data.
- [Examples](examples/) for neutral, charged, tabulated-potential, and custom
  Coulomb workflows.
- [Procedure](docs/PROCEDURE.md), [numerical methods](docs/NUMERICS.md),
  [statistics in plain language](docs/STATISTICS_IN_PLAIN_LANGUAGE.md), and
  [uncertainty checks](docs/UQ_CHECKS.md) for implementation and validation details.
- [API reference](docs/API_REFERENCE.md) for functions, classes, and settings.

After installing the `dev` extra, run `python -m pytest`. Use
`python -m pytest -m "not slow"` to skip the slower tests.

## Paper and Supplemental Material

This package accompanies H. Zhang, D. Bai, X. Zhang, and Z. Ren,
*Charged-particle scattering from trapped spectra: a data-driven generalization
of trap-contamination-free BERW*, the revised manuscript of
[arXiv:2509.11072](https://arxiv.org/abs/2509.11072). The paper and its
Supplemental Material describe the derivation, numerical methods, and
validation. The link opens the latest posted version.

The [shallow-state example](examples/05_shallow_bound_states.py) compares scattering
fits with and without negative trapped levels and extracts a free-space binding energy.

See [Reproducing the paper](reproduce_paper/README.md) for the data, scripts,
and instructions to regenerate the tables and figures.

The principal benchmarks use `method="calibration-based"`, `cal_degree="auto"` and
`cal_min_levels="L+3"` for both neutral and charged systems. For new calculations, the package uses
the analytic BERW function by default for neutral systems. Calibration-based fits require
at least $L+3$ in-window calibration levels per frequency by default. To include frequencies
with only one such level, set `cal_min_levels=1` (CLI `--cal-min-levels 1`). See the
[calibration-window study](docs/CAL_WINDOW_STUDY.md) for the effect on uncertainty bands.

Use `cal_degree="paper"` as shorthand for the three principal settings above.
Supply the corresponding system, spectrum and calibration data to reproduce a
specific benchmark. The preset leaves the interaction and extraction settings
unchanged. See the [numerical settings](docs/NUMERICS.md) for convergence checks.

Please cite the paper and the software. See [software citation metadata](CITATION.cff).

## Acknowledgments

Claude (Anthropic) and Codex (OpenAI) assisted with software development, code
review, numerical testing, and documentation. They also contributed suggestions
concerning statistical methodology, including regularization, model selection,
and uncertainty quantification. The authors are responsible for the scientific
interpretation, methodological decisions, and validation of the results.
