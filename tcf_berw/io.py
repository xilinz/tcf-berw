"""Level tables in, results out."""
from __future__ import annotations

import csv
import json

import numpy as np


def _validated_levels(levels, *, source="input", rows=None, duplicates=False):
    from .alerts import warn
    arrays = {}
    for name in ("omega_MeV", "E_MeV"):
        if name not in levels:
            raise ValueError(f"{source} is missing {name}. Expected omega_MeV,E_MeV.")
        x = np.asarray(levels[name], dtype=float)
        if x.ndim != 1 or x.size == 0:
            raise ValueError(f"{source} requires a nonempty, one-dimensional {name} array")
        positive = name == "omega_MeV"
        bad = ~np.isfinite(x)
        if positive:
            bad |= x <= 0
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            row = i + 1 if rows is None else rows[i]
            rule = "finite and positive" if positive else "finite"
            raise ValueError(f"{source}, row {row}: {name} must be {rule}")
        arrays[name] = x
    w, e = arrays.values()
    if len(w) != len(e):
        raise ValueError(f"{source}: omega_MeV and E_MeV must have equal lengths")
    if duplicates:
        repeated = len(w) - len(set(zip(w, e)))
        if repeated:
            warn(f"Found {repeated} repeated (omega_MeV, E_MeV) pair(s). All rows are retained. "
                 "Check that the repeated observations are intentional.")
    return arrays


def read_levels(path):
    """Read one trapped level per CSV row with the header omega_MeV,E_MeV.

    Supply positive trap frequencies and signed relative-motion energies in MeV.
    Additional columns are ignored. The returned arrays can be passed to fit().
    """
    values = {"omega_MeV": [], "E_MeV": []}
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [k.strip() for k in (reader.fieldnames or [])]
        if any(reader.fieldnames.count(k) != 1 for k in values):
            raise ValueError(f"{path}: expected a CSV header containing omega_MeV,E_MeV exactly once each")
        for record in reader:
            rows.append(reader.line_num)
            for key in values:
                try:
                    values[key].append(float(record[key]))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{path}, row {reader.line_num}: expected a number in {key}") from exc
    return _validated_levels(values, source=str(path), rows=rows)


def _json_ready(value):
    """Represent missing numerical results by JSON null."""
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def write_levels(path, levels):
    """Write {"omega_MeV": ..., "E_MeV": ...} as the CSV that read_levels reads (full float precision)."""
    levels = _validated_levels(levels)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["omega_MeV", "E_MeV"])
        for om, e in zip(levels["omega_MeV"], levels["E_MeV"]): w.writerow([repr(float(om)), repr(float(e))])


def save_result(res, prefix):
    """Save the fit and return its summary dictionary. The output directory must exist.

    - `{prefix}_summary.json` contains the system parameters, fit settings,
      alerts, K, jackknife band, posterior standard deviation and phase shifts
      at the probe energies.
    - `{prefix}_curve.csv` lists E_MeV, K_free, band, post_sd and phase_deg
      at 400 energies from the lowest retained level to the energy cap.
    - `{prefix}_levels.csv` lists E_MeV, omega_MeV, K_raw, fit_free, fit_trap
      and residual for each retained level.
    - `{prefix}_K.json` stores the fitted expansion when available.
      Use `K = tb.load_K(prefix)` and evaluate it with `K(E_MeV)`.

    Unavailable uncertainties are null in JSON and NaN in memory."""
    tl = lambda v: np.asarray(v, float).tolist()
    hyper = {k: v for k, v in res.hyper.items()}
    summary = dict(L=res.system.L, M_R=res.system.M_R, Z1Z2=res.system.Z1Z2, J=res.J, hyper=hyper,
                   probes_MeV=tl(res.probes_MeV), K=tl(res.K_probe), band=tl(res.band_probe),
                   post_sd=tl(res.post_probe), phase_deg=tl(res.phase_deg(res.probes_MeV, res.K_probe)))
    with open(f"{prefix}_summary.json", "w") as f:
        json.dump(_json_ready(summary), f, indent=1, default=float, allow_nan=False)
    if res.free is not None:
        res.free.save(f"{prefix}_K.json")
    from .extract import _quiet_range
    with _quiet_range(): ph = res._phase_pos(res.curve["E_MeV"], res.curve["K_free"])   # NaN below threshold
    for name, table in (("curve", dict(res.curve, phase_deg=ph)), ("levels", res.levels)):
        keys = list(table)
        with open(f"{prefix}_{name}.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n"); w.writerow(keys)
            for row in zip(*(np.asarray(table[k], float) for k in keys)): w.writerow([repr(float(x)) for x in row])
    return summary
