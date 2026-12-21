"""Coulomb wave functions F_L, G_L and their derivatives in rho = k r (mycoulfg_mix), and the function h(eta) of the
Coulomb-modified effective-range function (coulomb_heta_ufunc).  Used by tcf_berw.kfunc and the free-space solvers.
mpmath's fp Coulomb functions are not accurate enough; mycoulfg_mix uses the mp versions converted to float, and the
faster backend of coulomb_backend (mycoulfg) where that is reliable."""
import numpy as np
from mpmath import fp,mp
from scipy import special as ss
from .coulomb_backend import mycoulfg
mp.dps=20

coulomb_heta_ufunc = lambda eta : ( ss.psi(1j*eta)  + 0.5/(1j*eta) - np.log(1j*eta) )


def mycoulfg_mix(angL,eta,rho, hvalue, dirvalue):
    """F_L, dF_L/drho, G_L, dG_L/drho at rho = k r.  Beyond the classical turning point rho > eta + sqrt(eta^2 +
    L(L+1)) from mycoulfg (coulomb_backend), inside it from mpmath with numerical derivatives (step hvalue,
    direction dirvalue: 0 central, -1 left, 1 right)."""
    if rho> (eta + np.sqrt(eta**2+angL*(angL+1))) :
        f,df,g,dg,IFAIL=mycoulfg(angL,eta,rho)
        if(IFAIL!=0):
            from ..alerts import warn
            warn(f"Coulomb functions: mycoulfg returned IFAIL = {IFAIL} at L = {angL}, eta = {eta}, rho = {rho}")
    else:
        f = fp.mpf(mp.re(mp.coulombf(angL, eta, rho)))
        g = fp.mpf(mp.re(mp.coulombg(angL, eta, rho)))
        df = fp.mpf(mp.re(mp.diff(lambda x: mp.coulombf(angL, eta, x), rho, 1, h=hvalue, direction=dirvalue)))
        dg = fp.mpf(mp.re(mp.diff(lambda x: mp.coulombg(angL, eta, x), rho, 1, h=hvalue, direction=dirvalue)))

    return f, df, g, dg
