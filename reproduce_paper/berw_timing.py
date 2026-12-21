"""Run time of the two routes for neutral systems on the same cases, one after the other, n_jobs = 5.
The calibration-based method starts from an empty cache (calibration levels computed, as for a new user).
    python reproduce_paper/berw_timing.py  ->  reproduce_paper/results/berw_timing.json"""
import json, os, platform, sys, tempfile, time, warnings
from pathlib import Path

# Limit the BLAS thread count before importing the numerical libraries.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

sys.path.insert(0, os.environ.get("TCF_BERW_SRC", "."))
import tcf_berw as tb
warnings.simplefilter("ignore")


# The workflow runs under main(): fits with n_jobs > 1 start worker processes, which re-import this file on
# platforms and Python versions that do not fork (e.g. Python >= 3.14 on Linux, macOS, Windows).
def main():
    M_R = 4.758193725444
    cpu = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    out = {"environment": {"cpu": cpu or "unknown", "system": platform.system(),
                           "python": platform.python_version(), "workers": 5,
                           "blas_threads_per_worker": 1, "cache": "initially empty for each run",
                           "time_unit": "wall-clock seconds"}}
    for pot, L in (("ws", 0), ("gauss", 2), ("pb", 4)):
        name = f"{pot}_Z0_L{L}"; s = tb.System(L=L, M_R=M_R); lv = tb.read_levels(f"data/levels/{name}.csv")
        row = {}
        for method in ("calibration-free", "calibration-based"):
            with tempfile.TemporaryDirectory(prefix="tcfb_timing_") as cache:
                os.environ["TCF_BERW_POLE_CACHE"] = cache
                # Keep the same application levels in both timing runs.
                options = {"cal_min_levels": 1} if method == "calibration-based" else {}
                t0 = time.perf_counter(); p = tb.prepare(lv, s, method=method, n_jobs=5, **options); t1 = time.perf_counter()
                r = tb.solve(p, n_jobs=5); t2 = time.perf_counter()
                q = tb.quick_solve(p, "auto"); t3 = time.perf_counter()
            row[method] = dict(prepare_s=round(t1 - t0, 1), full_fit_s=round(t2 - t1, 1), quick_fit_s=round(t3 - t2, 2),
                               n_levels=p.hyper["n_levels"], n_slices=p.hyper["n_slices"])
            print(name, method, row[method], flush=True)
        out[name] = row
    json.dump(out, open("reproduce_paper/results/berw_timing.json", "w"), indent=1)


if __name__ == "__main__":
    main()
