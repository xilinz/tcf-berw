"""Charged Gaussian pole-count comparison in Supplemental Sec. S6.6.

Keep the first 151 poles and residues fixed. Only the added 150 entries
change the sum. The auxiliary and application evaluations use the same sum.
"""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
from threadpoolctl import threadpool_limits

from tcf_berw import FreeK
from tcf_berw.background import (_key, _pole_path, background, is_cached,
                                 precompute, save_npz)
from shallow_bound_states import (DATA, interaction, run, prepare, read,
                                  at_indices, phase_errors, write_csv)

CASE = "gauss_Z8_L0"
FOLDER = DATA/CASE
POLES = FOLDER/"poles"


def regenerate(jobs):
    """Recompute 301-pole sets and take only the tail above the published 151 poles."""
    low, _ = interaction(CASE)
    high, _ = interaction(CASE, 301)
    with np.load(FOLDER/"calibration.npz") as z:
        frequencies = np.unique(z["omega"])
    precompute(high, frequencies, n_jobs=jobs)
    for w in frequencies:
        base = background(low, w)
        extended = background(high, w)
        key = _key(high, w)[0]
        save_npz(POLES/Path(_pole_path(key)).name,
                 E_n=np.r_[base.E_n_list, extended.E_n_list[151:]],
                 residue=np.r_[base.residue_list, extended.residue_list[151:]],
                 key=repr(key))


def compare():
    """Exchange grid indices between cutoffs and refit the coefficients at each point."""
    reference = read(FOLDER/"reference.json")
    rows = []
    for mode in ("positive", "full"):
        for poles in (151, 301):
            p = prepare(CASE, poles, mode)
            for selection in (151, 301):
                indices = read(FOLDER/f"{mode}_{selection}.json")
                c, _, loss = at_indices(p, indices)
                model = FreeK.from_dict(read(FOLDER/f"{mode}_{poles}.json")["free"])
                model.c[:] = c
                errors = phase_errors(model, reference)
                rows.append(dict(mode=mode, poles=poles, selection_poles=selection,
                                 cv_loss=loss, phase_rms_deg=np.sqrt(np.mean(errors**2))))
    write_csv(DATA/"pole_convergence.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "replay", "compare", "rebuild-poles"])
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    # Keep independent 301-pole cache entries out of the matched cutoff test.
    with tempfile.TemporaryDirectory() as cache, threadpool_limits(1):
        os.environ["TCF_BERW_POLE_CACHE"] = cache
        if args.action == "rebuild-poles":
            os.environ.pop("TCF_BERW_POLE_DATA", None)
            regenerate(args.jobs)
        else:
            os.environ["TCF_BERW_POLE_DATA"] = str(POLES)
            high, _ = interaction(CASE, 301)
            with np.load(FOLDER/"calibration.npz") as z:
                if not all(is_cached(high, w) for w in np.unique(z["omega"])):
                    raise FileNotFoundError("Missing extended pole sets. Run the rebuild-poles action.")
            if args.action == "compare":
                compare()
            else:
                run(CASE, 301, args.action, args.jobs)

