"""Your own potential, from a table: trapped levels -> fit -> comparison with the exact free-space K.

In real use the levels come from your many-body calculation and only step 3 is needed.  Steps 1-2 generate levels
for a potential you give as a table, to try the method on a case where the answer is known.  The same is available
from the command line:
    python -m tcf_berw.solvers mesh    --N 120 --rmax 20 --out nodes.csv            # where to tabulate
    python -m tcf_berw.solvers levels  --local V.csv --L 0 --mass 469.45 --omegas 1:5:25 --out levels.csv
    python -m tcf_berw.solvers exact-K --local V.csv --L 0 --mass 469.45 --E 2:38:37 --out K_exact.csv
(a nonlocal kernel V_L(r, r') goes in with --nonlocal kernel.npz, arrays r_fm and V_MeV_per_fm).
"""
import numpy as np
import tcf_berw as tb


# The workflow runs under main(): fits with n_jobs > 1 start worker processes, which re-import this file on
# platforms and Python versions that do not fork (e.g. Python >= 3.14 on Linux, macOS, Windows).
def main():
    system = tb.System.from_mass(L=0, mass_MeV=469.45, Z1Z2=0)        # reduced mass in MeV; Z1Z2 = 8 for charged
    # (charged: the first run also computes the point-Coulomb pole sets of each new trap frequency, minutes each; cached)

    # 1. The table: the nuclear potential at the Gauss-Legendre nodes of [0, 20] fm (spectral interpolation between them).
    #    Here a Woods-Saxon; replace by your own values.  For Z1Z2 != 0, Coulomb is added (erf form, R_coul = 1.5 fm).
    r = tb.solvers.potential_mesh(N=120, r_max=20.0)
    V = -60.0 / (1.0 + np.exp((r - 1.5) / 0.5))
    pot = tb.solvers.Tabulated(r, V)

    # 2. Trapped levels on 25 trap frequencies, written as the table the package takes.
    levels = tb.solvers.level_table(pot, system, omegas_MeV=np.linspace(1.0, 5.0, 25))
    tb.write_levels("levels_tabulated.csv", levels)

    # 3. The extraction, and a check against the exact K of the same table.
    res = tb.fit(tb.read_levels("levels_tabulated.csv"), system, n_jobs=5)
    E = np.array([5.0, 15.0, 25.0, 35.0])
    K_exact = tb.solvers.free_K(pot, system, E)
    for e, ke, k, b in zip(E, K_exact, res.K_free(E), res.band(E)):
        print(f"E = {e:4.1f} MeV   K = {k:+.10f} +- {b:.1e}   exact {ke:+.10f}   error/band {abs(k - ke) / b:.2f}")


if __name__ == "__main__":
    main()
