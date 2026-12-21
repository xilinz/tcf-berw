# Contributing to tcf-berw

Use [GitHub Issues](https://github.com/xilinz/tcf-berw/issues) for questions,
bug reports and feature requests. For a numerical discrepancy, include the
package, Python, NumPy and SciPy versions, the channel, reduced mass, units,
energy window, fit settings and warnings. Provide a minimal example with
data that you are permitted to share.

## Testing a change

From a clone in a dedicated Python environment, install the package and run the checks.

```bash
python -m pip install -e ".[dev,paper]"
python -m pytest -m "not slow"
python scripts/make_api_reference.py --check
```

Run `python -m pytest` to include full fits. If public docstrings change,
regenerate the reference with `python scripts/make_api_reference.py`.
Run `python -m pytest tests/test_documentation.py` to check local links and headings.
For a numerical change, describe the physical motivation and include a test
or an independent reference calculation. See the [validation guide](docs/VALIDATION.md).
Submit a pull request with the commands run and any changes in numerical results.
