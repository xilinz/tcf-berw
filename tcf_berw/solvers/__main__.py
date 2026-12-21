"""Generate trapped spectra and compute free-space reference values for a tabulated interaction.

    python -m tcf_berw.solvers mesh    --N 120 --rmax 20 --out nodes.csv
    python -m tcf_berw.solvers levels  --local V.csv   --L 0 --mass 469.45 --Z1Z2 8 --omegas 1:5:25 --out levels.csv
    python -m tcf_berw.solvers exact-K --local V.csv   --L 0 --mass 469.45 --Z1Z2 8 --E 1:40:79   --out K.csv

Local table: two columns r_fm, V_MeV (CSV or whitespace; header and '#' lines optional).  Nonlocal table (--nonlocal):
an .npz with arrays r_fm (n) and V_MeV_per_fm (n, n), or a three-column file r_fm, rp_fm, V_MeV_per_fm on the full
n x n grid; the kernel is the partial-wave one, V_L(r, r'), for the --L given.  Tabulate on the nodes printed by
'mesh' (Gauss-Legendre points of [0, r_max]) for spectral accuracy; any other grid is spline-interpolated.
The table is the nuclear part only; the Coulomb force follows from --Z1Z2 and --coulomb/--Rcoul.
"""
from __future__ import annotations

import argparse
import csv

import numpy as np


def _grid(spec):
    """'a:b:n' -> linspace(a, b, n); 'x,y,z' -> list."""
    if ":" in spec:
        a, b, n = spec.split(":"); return np.linspace(float(a), float(b), int(n))
    return np.array([float(x) for x in spec.split(",")])


def _rows(path):
    out = []
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line: continue
            try: out.append([float(x) for x in line.replace(",", " ").split()])
            except ValueError: continue                      # header line
    return np.array(out)


def _interaction(a, cut_fm=0.0):
    """The tabulated interaction; with cut_fm > 0 the same interaction with V set to zero beyond r_max - cut_fm
    (None if the table is too short for that)."""
    from . import Tabulated, TabulatedNonlocal
    from .interactions import Local, Nonlocal
    kw = dict(coulomb=a.coulomb, R_coul=a.Rcoul)
    if a.local:
        d = _rows(a.local)
        if d.ndim != 2 or d.shape[1] < 2: raise SystemExit(f"{a.local}: expected two columns r_fm, V_MeV")
        inter = Tabulated(d[:, 0], d[:, 1], **kw)
        if not cut_fm: return inter
        rc = float(d[-1, 0]) - cut_fm
        return None if rc <= 0 else Local(lambda x: np.where(np.asarray(x) <= rc, inter.V(x), 0.0), inter.coulomb, inter.R_coul, inter.name)
    if a.nonlocal_.endswith(".npz"):
        z = np.load(a.nonlocal_); inter = TabulatedNonlocal(z["r_fm"], z["V_MeV_per_fm"], **kw)
    else:
        d = _rows(a.nonlocal_)
        r = np.unique(d[:, 0]); n = r.size
        if d.shape[0] != n * n: raise SystemExit(f"{a.nonlocal_}: expected the full {n} x {n} grid, got {d.shape[0]} rows")
        V = np.full((n, n), np.nan)
        V[np.searchsorted(r, d[:, 0]), np.searchsorted(r, d[:, 1])] = d[:, 2]
        if np.isnan(V).any(): raise SystemExit(f"{a.nonlocal_}: the (r, r') pairs do not form a grid")
        inter = TabulatedNonlocal(r, V, **kw)
    if not cut_fm: return inter
    rc = inter.r_max - cut_fm
    if rc <= 0: return None
    kern = lambda x, y: np.where((np.asarray(x) <= rc) & (np.asarray(y) <= rc), inter.kernel(x, y), 0.0)
    import dataclasses
    return dataclasses.replace(inter, kernel=kern)


def _system(a):
    from .. import System
    return System.from_mass(a.L, a.mass, a.Z1Z2, E_cap_MeV=a.Ecap)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tcf_berw.solvers", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mesh", help="print the recommended table nodes (Gauss-Legendre points of [0, rmax])")
    m.add_argument("--N", type=int, default=120); m.add_argument("--rmax", type=float, default=20.0)
    m.add_argument("--out", default=None, help="write one r_fm per line (default: stdout)")
    for name, hlp in (("levels", "trapped levels -> the (omega_MeV, E_MeV) table tcf_berw fit takes"),
                      ("exact-K", "exact free-space K(E) and phase shift, to score an extraction")):
        p = sub.add_parser(name, help=hlp)
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--local", help="table r_fm, V_MeV")
        g.add_argument("--nonlocal", dest="nonlocal_", help="kernel table (.npz or r_fm, rp_fm, V_MeV_per_fm)")
        p.add_argument("--L", type=int, required=True)
        p.add_argument("--mass", type=float, required=True, help="reduced mass mu c^2 in MeV")
        p.add_argument("--Z1Z2", type=float, default=0.0)
        p.add_argument("--coulomb", choices=("erf", "point"), default="erf", help="short-range form of the Coulomb force (any other form: coulomb=V_C(r) in the Python interface)")
        p.add_argument("--Rcoul", type=float, default=1.5, help="charge radius for --coulomb erf (fm)")
        p.add_argument("--Ecap", type=float, default=40.0, help="keep levels 0 < E < Ecap (MeV)")
        p.add_argument("--out", required=True)
        if name == "levels":
            p.add_argument("--omegas", required=True, help="trap frequencies in MeV: a:b:n or x,y,z")
            p.add_argument("--rtol", type=float, default=1e-10, help="relative convergence of the levels in mesh and box")
        else: p.add_argument("--E", required=True, help="energies in MeV: a:b:n or x,y,z")
    a = ap.parse_args(argv)

    if a.cmd == "mesh":
        from . import potential_mesh
        r = potential_mesh(a.N, a.rmax)
        txt = "\n".join(repr(float(x)) for x in r)
        if a.out: open(a.out, "w").write("r_fm\n" + txt + "\n")
        else: print(txt)
        return
    from . import level_table, free_K
    inter, system = _interaction(a), _system(a)
    if a.cmd == "levels":
        from ..io import write_levels
        lv = level_table(inter, system, _grid(a.omegas), E_max_MeV=a.Ecap, rtol=a.rtol)
        write_levels(a.out, lv)
        print(f"{inter.name}: {lv['E_MeV'].size} levels on {np.unique(lv['omega_MeV']).size} trap frequencies -> {a.out}")
    else:
        from ..core.Constants import hbarc as HB
        from ..kfunc import delta_from_K
        E = _grid(a.E); K = free_K(inter, system, E)
        ph = np.degrees(delta_from_K(K, E / HB, system.L, system.M_R, system.alpha_c))     # same convention as fit()
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n"); w.writerow(["E_MeV", "K_fm^-(2L+1)", "phase_deg"])
            for row in zip(E, K, ph): w.writerow([repr(float(x)) for x in row])
        print(f"{inter.name}: K at {E.size} energies -> {a.out}")
        # tail sensitivity: the same table cut 2 fm earlier (an upper bound on what is lost beyond the table's end)
        cut = _interaction(a, cut_fm=2.0)
        if cut is not None:
            s = float(np.max(np.abs(free_K(cut, system, E) / K - 1)))
            print(f"tail sensitivity (table cut 2 fm earlier): max |dK/K| = {s:.1e}"
                  + ("  -- extend the table to larger r" if s > 1e-8 else ""))


if __name__ == "__main__":
    main()
