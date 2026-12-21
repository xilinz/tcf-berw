"""A nonlocal interaction with your own Coulomb form: a Perey-Buck kernel as a table + a sum-of-Gaussians charge.

coulomb= takes the FULL Coulomb potential V_C(r) in MeV (r in fm, called with arrays), for local and nonlocal
interactions alike.  It must reach Z1Z2 e^2 / r at large r; build it with tb.solvers.E2_MEV_FM, the package's
e^2 = alpha_EM hbar c.  Use a smooth form: a uniformly charged sphere is NOT built in and gives low accuracy
(its kink limits the levels to ~2e-8 and the nonlocal K to ~1e-7; see help(tb.solvers.Local)).
Run from the repository root:  python examples/04_custom_coulomb.py   (a few seconds)
"""
import numpy as np
from scipy.special import erf
import tcf_berw as tb
from tcf_berw.core.nonlocal_potential import pb_radial_kernel_MeV_per_fm


# The workflow runs under main(): fits with n_jobs > 1 start worker processes, which re-import this file on
# platforms and Python versions that do not fork (e.g. Python >= 3.14 on Linux, macOS, Windows).
def main():
    Z1Z2, L = 8, 0
    system = tb.System.from_mass(L=L, mass_MeV=469.45, Z1Z2=Z1Z2)

    # the strong interaction: a partial-wave kernel V_L(r, r') in MeV/fm on the Gauss-Legendre nodes (here Perey-Buck)
    r = tb.solvers.potential_mesh(120, 20.0)
    x, y = np.meshgrid(r, r, indexing="ij")
    V = pb_radial_kernel_MeV_per_fm(x, y, L, 71.0, 1.5, 0.5, 0.85)

    # your Coulomb form: the field of a sum-of-Gaussians charge density (weights 0.6 / 0.4, widths 0.9 / 1.6 fm)
    e2 = tb.solvers.E2_MEV_FM
    V_C = lambda r: Z1Z2 * e2 * (0.6 * erf(r / 0.9) + 0.4 * erf(r / 1.6)) / r

    pot = tb.solvers.TabulatedNonlocal(r, V, coulomb=V_C)
    pot_erf = tb.solvers.TabulatedNonlocal(r, V, coulomb="erf", R_coul=1.5)    # the default form, for comparison

    omegas = np.linspace(1.0, 3.0, 5)
    levels = tb.solvers.level_table(pot, system, omegas_MeV=omegas)
    print(f"{len(levels['E_MeV'])} trapped levels on {len(omegas)} trap frequencies; lowest three:",
          np.round(levels["E_MeV"][:3], 8))
    E = np.array([5.0, 10.0, 20.0, 30.0])
    K, K_erf = tb.solvers.free_K(pot, system, E), tb.solvers.free_K(pot_erf, system, E)
    for e, k, ke in zip(E, K, K_erf):
        print(f"E = {e:4.1f} MeV   exact K {k:+.10f}   (single Gaussian charge, R_coul = 1.5 fm: {ke:+.10f})")

    # The extraction needs only the levels and Z1Z2 -- the Coulomb form enters through the levels:
    #   tb.write_levels("levels_sog.csv", tb.solvers.level_table(pot, system, omegas_MeV=np.linspace(1, 6, 20)))
    #   print(tb.estimate(tb.read_levels("levels_sog.csv"), system, n_jobs=5))    # charged: pole sets first
    #   res = tb.fit(tb.read_levels("levels_sog.csv"), system, n_jobs=5); tb.plot_cv(res)


if __name__ == "__main__":
    main()
