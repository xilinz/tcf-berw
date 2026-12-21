"""The trap background U0.

U0(E; omega) = - sum_i R_i / (E - E_i) (E / E_i)^(L+2): the subtracted pole sum of the trap + POINT-Coulomb
Hamiltonian (by default 151 poles, n = 0..150).  It never involves the interaction, so it is shared by the calibration and the application.
Poles/residues: analytic for neutral systems; for charged systems a Lagrange-mesh diagonalisation with
shooting-refined energies and residues below 150 MeV -- minutes per trap frequency, hence cached on disk
(~/.cache/tcf_berw/poles, or $TCF_BERW_POLE_CACHE).
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

from .core.poles import BackgroundU0Calculator
from .core.separable import SeparableInteraction
from .system import System
from .core.Constants import hbarc as HBARC

POLE_RTOL = 1e-10
SOLVER_VERSION = "0722350698b8"     # part of the pole-cache key; change only with the pole solver


def _cache_dir():
    return os.environ.get("TCF_BERW_POLE_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "tcf_berw", "poles"))


def _data_dirs():
    """Read-only directories of shipped pole sets, searched after the cache: those in TCF_BERW_POLE_DATA
    (os.pathsep-separated), then the pole sets installed with the package (tcf_berw/data/poles)."""
    dirs = [d for d in os.environ.get("TCF_BERW_POLE_DATA", "").split(os.pathsep) if d]
    shipped = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "poles")
    if os.path.isdir(shipped):
        dirs.append(shipped)
    return dirs


def _pole_path(key):
    h = hashlib.sha256((repr(key) + "|" + SOLVER_VERSION).encode()).hexdigest()[:20]
    return os.path.join(_cache_dir(), f"poles_{h}.npz")


def _find_pole_file(key):
    """The cached or shipped pole file of key, or None.  A file is used only if its name (the hash of the full key and
    SOLVER_VERSION) matches, so a shipped set is never applied to a different system."""
    p = _pole_path(key)
    if os.path.exists(p):
        return p
    for d in _data_dirs():
        q = os.path.join(d, os.path.basename(p))
        if os.path.exists(q):
            return q
    return None


_MEM = {}


def save_npz(path, **arrays):
    """Write an .npz atomically (temporary file in the same directory, then rename): concurrent processes computing the
    same cache entry never see a partial file, and the last complete write wins (all writers hold identical data)."""
    import tempfile
    d = os.path.dirname(path); os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp): os.remove(tmp)
        raise


def load_npz(path):
    """Cached arrays as a dict, or None if the file is missing or unreadable (then it is recomputed and rewritten)."""
    try:
        with np.load(path) as d:
            return {k: d[k] for k in d.files}
    except (OSError, ValueError, EOFError, KeyError):
        return None


def _key(system: System, omega):
    ac = system.alpha_c
    mode = "analytic" if ac == 0.0 else "numeric"
    method = "ode_ls" if ac == 0.0 else "ode_shoot"
    # Analytic neutral poles are evaluated at the requested frequency. Rounding
    # close inputs together makes the residual U - U0 depend on call order.
    # Only charged sets use the persistent, rounded on-disk identifiers.
    if mode == "analytic":
        key = (float(system.M_R), float(omega), int(system.L), 0.0,
               system.pole_count - 1, mode, method, POLE_RTOL)
        return key, mode, method
    key = (round(float(system.M_R), 12), round(float(omega), 12), int(system.L), round(float(ac), 12),
            system.pole_count - 1, mode, method, POLE_RTOL)
    if ac and system.shoot_max_MeV != 150.0:
        key += ("shoot_max_MeV", float(system.shoot_max_MeV))
    return key, mode, method


def _one_pole_set(args):
    """Worker: compute (and cache on disk) the pole set of one trap frequency with one BLAS thread; returns minutes."""
    import time
    from threadpoolctl import threadpool_limits
    system, omega = args
    t0 = time.time()
    with threadpool_limits(1):
        background(system, omega, note=False)
    return (time.time() - t0) / 60


def precompute(system: System, omegas, n_jobs=1):
    """Compute the missing charged pole sets for the trap frequencies `omegas` (fm^-1), n_jobs at a time, into the
    disk cache (neutral systems and cached frequencies cost nothing).  fit() calls this before the calibration."""
    todo = [float(w) for w in np.unique(np.asarray(omegas, float)) if not is_cached(system, float(w))]
    if not todo:
        return
    if n_jobs > 1 and len(todo) > 1:
        import sys, time
        from concurrent.futures import ProcessPoolExecutor, as_completed
        talk = os.environ.get("TCF_BERW_ADVICE", "1") != "0"
        p = min(int(n_jobs), len(todo)); t0 = time.time()
        if talk:
            print(f"tcf-berw: computing {len(todo)} background pole sets (L = {system.L}), {p} at a time; "
                  f"cached in {_cache_dir()}", file=sys.stderr, flush=True)
        with ProcessPoolExecutor(p) as ex:
            futs = {ex.submit(_one_pole_set, (system, w)): w for w in todo}
            for i, f in enumerate(as_completed(futs), 1):
                m = f.result()
                if talk:
                    print(f"tcf-berw:   pole set {i}/{len(todo)} done: omega = {futs[f] * HBARC:.4g} MeV "
                          f"({m:.1f} min; {(time.time() - t0) / 60:.1f} min elapsed)", file=sys.stderr, flush=True)
    else:
        for w in todo:
            background(system, w)


def is_cached(system: System, omega):
    """True if the background of trap frequency omega (fm^-1) costs nothing: neutral (analytic), in memory, or on disk."""
    key, mode, _ = _key(system, omega)
    return mode == "analytic" or key in _MEM or _find_pole_file(key) is not None


def background(system: System, omega, note=None):
    """BackgroundU0Calculator for one trap frequency omega (fm^-1).  note: print progress when computing a pole set
    (default: unless TCF_BERW_ADVICE=0)."""
    ac = system.alpha_c
    key, mode, method = _key(system, omega)
    if key in _MEM:
        return _MEM[key]
    poles = None
    p = _pole_path(key)
    found = _find_pole_file(key) if mode != "analytic" else None
    if found is not None:
        d = load_npz(found)
        if d is not None: poles = (d["E_n"], d["residue"])
    bare = SeparableInteraction(M_R=system.M_R, alpha_c=ac, omega=float(omega), l_ang=system.L, R_range=1.2)
    if note is None: note = os.environ.get("TCF_BERW_ADVICE", "1") != "0"
    note = note and poles is None and mode != "analytic"
    if note:
        import sys, time
        t0 = time.time()
        print(f"tcf-berw: computing background pole set, omega = {float(omega) * HBARC:.4g} MeV, L = {system.L} "
              f"(not cached; a few minutes) ...", file=sys.stderr, flush=True)
    bg = BackgroundU0Calculator(bare, N_max=system.pole_count - 1, shoot_max_MeV=system.shoot_max_MeV, rtol_for_poles=POLE_RTOL, pole_mode=mode,
                                residue_method=method, poles=poles)
    if poles is None and mode != "analytic":
        save_npz(p, E_n=np.asarray(bg.E_n_list, float), residue=np.asarray(bg.residue_list, float), key=repr(key))
        if note:
            print(f"tcf-berw:   done in {(time.time() - t0) / 60:.1f} min, cached in {_cache_dir()}", file=sys.stderr,
                  flush=True)
    _MEM[key] = bg
    return bg


def U0(system: System, E, omega):
    """The background U0(E) = - sum_i R_i / (E - E_i) (E / E_i)^(L+2) at energies E (fm^-1, array) on one trap
    frequency omega (fm^-1): by default 151 poles E_i and residues R_i of the trap + point-Coulomb Hamiltonian (analytic for
    neutral systems; computed once per trap frequency and cached on disk for charged ones)."""
    bg = background(system, omega)
    return np.array([bg.compute_U0_background(float(e), u0_mode="trap_sub_only", mu=system.mu)
                     for e in np.atleast_1d(E)])
