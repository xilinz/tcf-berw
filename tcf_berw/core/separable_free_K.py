"""Exact free-space K of the separable calibration lam |g><g| + point Coulomb (FreeSpaceSolver), from the Coulomb
Green's function of the form factor g.  Supplies K_exact for the calibration (tcf_berw.calibration) and for
tcf_berw.solvers.Separable.  Natural units."""
import math
import numpy as np
import scipy.special as ss
from mpmath import mp
from .coulomb_backend import mycoulfg, coulomb_backend_name
from numpy.polynomial.chebyshev import Chebyshev, chebpts1
from .coulomb_funcs import coulomb_heta_ufunc


# Only the function values enter the overlap integrals.
def _fast_fg_rescaled(angL, eta, rho):
    if coulomb_backend_name() != "mpmath" and rho > (eta + np.sqrt(eta**2 + angL*(angL+1))):
        f, _, g, _, _ = mycoulfg(angL, eta, rho)
        c_l = float(mp.re(mp.coulombc(angL, eta)))
        return float(f) / c_l * (eta**(angL+1)), float(g) * c_l / (eta**angL)
    else:
        f = mp.re(mp.coulombf(angL, eta, rho))
        g = mp.re(mp.coulombg(angL, eta, rho))
        c_l = mp.re(mp.coulombc(angL, eta))
        # Cancel the barrier factor before conversion if C_L squared
        # approaches underflow in double precision.
        if c_l < np.sqrt(np.finfo(float).tiny):
            return float(f / c_l * eta**(angL + 1)), float(g * c_l / eta**angL)
        f, g, c_l = float(f), float(g), float(c_l)
        return f / c_l * (eta**(angL+1)), g * c_l / (eta**angL)

fast_fg_rescaled_ufunc = np.frompyfunc(_fast_fg_rescaled, 3, 2)


class FreeSpaceSolver:
    """
    Free-space separable K by Gauss-Legendre integration and Chebyshev interpolation.
    """
    def __init__(self, interaction, r_max_factor=None, N_GL=None, N_cheb=None):
        """
        Omit all grid arguments for adaptive integration. Supplying any
        grid argument selects a fixed grid for numerical comparisons.
        Unspecified fixed parameters then default to 8.5, 80 and 60.

        Parameters
        ----------
        interaction  : Instance of SeparableInteraction
        r_max_factor : float, domain multiplier for the numerical integration
        N_GL         : int, number of Gauss-Legendre points for the 2D mesh
        N_cheb       : int, number of Chebyshev nodes for the 1D spectral fit
        """
        self.inter = interaction
        self.automatic = r_max_factor is None and N_GL is None and N_cheb is None
        if self.automatic:
            return
        # Explicit grid mode preserves the original low-level defaults.
        r_max_factor = 8.5 if r_max_factor is None else r_max_factor
        N_GL = 80 if N_GL is None else N_GL
        N_cheb = 60 if N_cheb is None else N_cheb
        self.r_max = r_max_factor * self.inter.R
        self.N_GL = N_GL
        self.N_cheb = N_cheb
        
        z, w = ss.roots_legendre(self.N_GL)
        
        self.r_outer = (self.r_max / 2.0) * (z + 1.0)
        self.w_outer = (self.r_max / 2.0) * w
        self.g_outer = self.inter.reduced_form_factor_ir_wo_wts(self.r_outer)
        
        r_col = self.r_outer[:, np.newaxis]
        z_row = z[np.newaxis, :]
        w_row = w[np.newaxis, :]
        
        self.r_inner = (r_col / 2.0) * (z_row + 1.0)
        self.w_inner = (r_col / 2.0) * w_row
        self.g_inner = self.inter.reduced_form_factor_ir_wo_wts(self.r_inner)

    def _compute_ERE_parameters(self, k, eta):
        """
        Centralizes the evaluation of the TCF-BERW Effective Range Expansion factors.
        Returns the C_scale (multiplier for cot(delta)) and H_term (analytical continuation).
        """
        L = self.inter.l
        double_factorial = math.prod(range(2 * L + 1, 0, -2)) if L > 0 else 1.0
        
        # 1. C_scale = k^{2L+1} * [C_L^{TCF-BERW}]^2
        C_l_mpmath = float(mp.re(mp.coulombc(L, eta)))
        C_scale = (C_l_mpmath * double_factorial)**2 * (k ** (2 * L + 1))
        
        # 2. H_term = k^{2L+1} * 2 * eta * v_L(eta) * Re[h(eta)]
        if L == 0:
            v_L = 1.0
        else:
            v_L = np.prod([1.0 + (eta**2 / j**2) for j in range(1, L + 1)])
            
        heta = complex(coulomb_heta_ufunc(eta))
        H_term = (k ** (2 * L + 1)) * 2.0 * eta * v_L * np.real(heta)
        
        return C_scale, H_term

    
    def _compute_Jc_below_threshold_neutral(self, E):
        """
        Below-threshold (E<0) neutral Green's-function overlap by analytic
        continuation k -> i*kappa (kappa=sqrt(2 M_R|E|)).  The regular/irregular
        free solutions j_L, y_L at imaginary argument become the modified
        spherical Bessel functions; K(E)=p^{2L+1}cot d is real-analytic in E=k^2
        for a short-range separable potential, so this is the correct
        continuation (validated: K continuous & smooth across E=0, Im K = 0).

        Returns COMPLEX (Re_Jc, Im_Jc) evaluated at k=i*kappa; the caller pairs
        them with k=i*kappa in the k^{2L+1} prefactor so the assembled K is real.
        Neutral only (alpha_c == 0).
        """
        L = self.inter.l
        kappa = np.sqrt(2.0 * self.inter.M_R * abs(E))
        k = 1j * kappa
        r_cheb = 0.5 * self.r_max * (chebpts1(self.N_cheb) + 1.0)
        g_tilde = self.inter.reduced_form_factor_ir_wo_wts(r_cheb)
        rho = k * r_cheb

        def _sj(n, z):   # spherical Bessel j_n at complex argument
            return complex(mp.sqrt(mp.pi / (2 * z)) * mp.besselj(n + 0.5, z))

        def _sy(n, z):   # spherical Bessel y_n at complex argument
            return complex(mp.sqrt(mp.pi / (2 * z)) * mp.bessely(n + 0.5, z))

        f_cheb = np.array([rho[i] * _sj(L, rho[i]) for i in range(len(rho))])
        g_cheb = np.array([-rho[i] * _sy(L, rho[i]) for i in range(len(rho))])
        gf_cheb = g_tilde * f_cheb
        gg_cheb = g_tilde * g_cheb
        gf_interp = Chebyshev.fit(r_cheb, gf_cheb, deg=self.N_cheb - 1, domain=[0.0, self.r_max])
        gg_interp = Chebyshev.fit(r_cheb, gg_cheb, deg=self.N_cheb - 1, domain=[0.0, self.r_max])
        gf_resc_outer = gf_interp(self.r_outer)
        gg_resc_outer = gg_interp(self.r_outer)
        gf_resc_inner = gf_interp(self.r_inner)
        I_r = np.sum(self.w_inner * gf_resc_inner, axis=1)
        Re_Jc = -2.0 * (2.0 * self.inter.M_R / k) * np.sum(self.w_outer * gg_resc_outer * I_r)
        overlap_gf_resc = np.sum(self.w_outer * gf_resc_outer)
        Im_Jc = -(2.0 * self.inter.M_R / k) * overlap_gf_resc**2
        return Re_Jc, Im_Jc

    def _phi_chi_below_charged(self, L, eta_k, rho_k):
        """Rescaled regular/irregular Coulomb solutions continued to E < 0.

        Returns (phi, chi) evaluated on the array rho_k = kappa*r, both REAL.
        phi is the continuation of the code's rescaled f_L (regular ~ r^(L+1)),
        chi the continuation of the rescaled g_L, normalized so that the
        r-Wronskian keeps its above-threshold value W_r[phi,chi] = -M_R*alpha_c
        (which is E- and L-independent for this rescaling).

        See docs/BELOW_THRESHOLD_CHARGED_ERE.md Sec. 3.  mp.coulombf/coulombg
        cannot be used here (they fail at imaginary eta/rho), so the Whittaker
        representation is used instead.
        """
        ek = float(eta_k)
        # N_L = 2^L eta_k^-L Gamma(L+1+eta_k) / Gamma(2L+2)
        N_L = float(mp.mpf(2) ** L * mp.mpf(ek) ** (-L)
                    * mp.gamma(L + 1 + ek) / mp.gamma(2 * L + 2))
        phi = np.empty(len(rho_k), dtype=float)
        chi = np.empty(len(rho_k), dtype=float)
        for i, rk in enumerate(np.asarray(rho_k, dtype=float)):
            z = mp.mpf(rk)
            phi[i] = float((ek * z) ** (L + 1) * mp.e ** z
                           * mp.hyp1f1(L + 1 - ek, 2 * L + 2, -2 * z))
            chi[i] = N_L * float(mp.whitw(-ek, L + mp.mpf(1) / 2, 2 * z))
        return phi, chi

    def _K_below_threshold_charged(self, E, lambda_coup):
        """Charged effective-range function K_C continued to E <= 0.

        Uses the closed form of docs/BELOW_THRESHOLD_CHARGED_ERE.md Sec. 2-3,

            K_C = -[(2L+1)!!]^2 (M_R a_c)^(2L+2) / (2 M_R O_k^2)
                  * (1/lam - J_k)  +  H_k

        in which the Coulomb barrier factor C_L(eta) has cancelled
        ANALYTICALLY (because k*eta = M_R*alpha_c is energy-independent).  This
        is what makes the charged case tractable: mp.coulombf/coulombg fail at
        imaginary eta and rho, so C_L is never evaluated there.

        Returns a real float.  Neutral systems must not reach this method.
        """
        L = self.inter.l
        M_R, a_c = self.inter.M_R, self.inter.alpha_c
        kappa = np.sqrt(2.0 * M_R * abs(E))

        pts = chebpts1(self.N_cheb)
        r_cheb = 0.5 * self.r_max * (pts + 1.0)
        g_tilde_cheb = self.inter.reduced_form_factor_ir_wo_wts(r_cheb)
        if E == 0:
            # At zero energy use the regular and decaying modified Bessel
            # solutions with phi ~ (M_R a_c r)^(L+1) and W_r = -M_R a_c.
            x = M_R * a_c * r_cheb
            z = np.sqrt(8 * x)
            norm = ss.gamma(2 * L + 2) / 2.0**(L + 0.5)
            phi_cheb = norm * np.sqrt(x) * ss.iv(2 * L + 1, z)
            chi_cheb = (2 / norm) * np.sqrt(x) * ss.kv(2 * L + 1, z)
        else:
            eta_k = (M_R * a_c) / kappa
            phi_cheb, chi_cheb = self._phi_chi_below_charged(L, eta_k, kappa * r_cheb)

        gf_interp = Chebyshev.fit(r_cheb, g_tilde_cheb * phi_cheb,
                                  deg=self.N_cheb - 1, domain=[0.0, self.r_max])
        gg_interp = Chebyshev.fit(r_cheb, g_tilde_cheb * chi_cheb,
                                  deg=self.N_cheb - 1, domain=[0.0, self.r_max])
        gf_outer = gf_interp(self.r_outer)
        gg_outer = gg_interp(self.r_outer)
        gf_inner = gf_interp(self.r_inner)

        # J_k: same construction and normalization as the E>0 charged Re_Jc
        I_r = np.sum(self.w_inner * gf_inner, axis=1)
        J_k = -(4.0 / a_c) * np.sum(self.w_outer * gg_outer * I_r)
        O_k = np.sum(self.w_outer * gf_outer)

        dfac = float(math.prod(range(2 * L + 1, 0, -2))) if L > 0 else 1.0
        prefac = -(dfac ** 2) * (M_R * a_c) ** (2 * L + 2) / (2.0 * M_R * O_k ** 2)

        if E == 0:
            # The Coulomb subtraction term vanishes as k^2.
            return float(prefac * (1.0 / lambda_coup - J_k))

        # H_k = Re[ k^(2L+1) * 2*eta * v_L(eta) * h(eta) ] at k=i*kappa,
        # eta=-i*eta_k.  Each factor is real (docs Sec. 3.3); take Re of the
        # complex assembly rather than tracking (-1)^L by hand.
        v_L = 1.0 if L == 0 else float(
            np.prod([1.0 - (eta_k ** 2 / j ** 2) for j in range(1, L + 1)]))
        h_below = float(ss.psi(eta_k) + 0.5 / eta_k - np.log(eta_k))
        H_k = float(np.real(((1j * kappa) ** (2 * L + 1))
                            * 2.0 * (-1j * eta_k) * v_L * h_below))

        K = prefac * (1.0 / lambda_coup - J_k) + H_k
        return float(K)

    def _compute_Jc_components(self, E, *, scaled=False):
        """
        Return Re[J_c] and Im[J_c]. For positive charged energies with
        scaled=True the second result is the squared rescaled overlap.
        Branches the analytical integration scaling depending on whether the system 
        is purely neutral or charged.
        """
        # Below-threshold neutral: analytic continuation k -> i*kappa (E>0 path
        # below is left bit-for-bit unchanged).
        if E < 0 and self.inter.alpha_c == 0.0:
            return self._compute_Jc_below_threshold_neutral(E)

        # Determine momentum (real for E>0, imaginary magnitude for E<0)
        k = np.sqrt(2.0 * self.inter.M_R * E) if E > 0 else np.sqrt(2.0 * self.inter.M_R * abs(E))

        pts = chebpts1(self.N_cheb)
        r_cheb = 0.5 * self.r_max * (pts + 1.0)
        rho_cheb = k * r_cheb
        
        g_tilde_cheb = self.inter.reduced_form_factor_ir_wo_wts(r_cheb)

        if self.inter.alpha_c == 0.0:
            # =================================================================
            # STRICTLY NEUTRAL SYSTEM (alpha_c = 0)
            # =================================================================
            L = self.inter.l
            
            # Use exact analytical spherical Bessel functions to avoid Fortran overhead
            f_cheb = rho_cheb * ss.spherical_jn(L, rho_cheb)
            g_cheb = -rho_cheb * ss.spherical_yn(L, rho_cheb) # Note the standard -y_L convention
            
            # Smoothly interpolate the product of the form factor and wave functions
            gf_cheb = g_tilde_cheb * f_cheb
            gg_cheb = g_tilde_cheb * g_cheb
            
            gf_interp = Chebyshev.fit(r_cheb, gf_cheb, deg=self.N_cheb-1, domain=[0.0, self.r_max])
            gg_interp = Chebyshev.fit(r_cheb, gg_cheb, deg=self.N_cheb-1, domain=[0.0, self.r_max])

            gf_resc_outer = gf_interp(self.r_outer)
            gg_resc_outer = gg_interp(self.r_outer)
            gf_resc_inner = gf_interp(self.r_inner)

            # Integrate inner region
            integrand_inner = self.w_inner * gf_resc_inner
            I_r = np.sum(integrand_inner, axis=1)

            # Integrate outer region
            integrand_outer = self.w_outer * gg_resc_outer * I_r
            Re_Jc_int = np.sum(integrand_outer)
            
            # The two triangular halves of the Green function integral are equal.
            Re_Jc = - 2 * (2.0 * self.inter.M_R / k) * Re_Jc_int

            # Compute imaginary overlap
            overlap_gf_resc = np.sum(self.w_outer * gf_resc_outer)
            Im_Jc_resc = overlap_gf_resc**2
            Im_Jc = - (2.0 * self.inter.M_R / k) * Im_Jc_resc

            return Re_Jc, Im_Jc

        else:
            # =================================================================
            # CHARGED SYSTEM (alpha_c > 0)
            # =================================================================
            eta = (self.inter.M_R * self.inter.alpha_c) / k
            
            # Extract rescaled Coulomb functions
            f_cheb, g_cheb = fast_fg_rescaled_ufunc(self.inter.l, eta, rho_cheb)
            f_cheb = np.asarray(f_cheb, dtype=float)
            g_cheb = np.asarray(g_cheb, dtype=float)
            
            # The form factor cancels the 1/r^L singularity of G_L.
            gf_cheb = g_tilde_cheb * f_cheb
            gg_cheb = g_tilde_cheb * g_cheb
            
            gf_interp = Chebyshev.fit(r_cheb, gf_cheb, deg=self.N_cheb-1, domain=[0.0, self.r_max])
            gg_interp = Chebyshev.fit(r_cheb, gg_cheb, deg=self.N_cheb-1, domain=[0.0, self.r_max])

            gf_resc_outer = gf_interp(self.r_outer)
            gg_resc_outer = gg_interp(self.r_outer)
            gf_resc_inner = gf_interp(self.r_inner)

            integrand_inner = self.w_inner * gf_resc_inner
            I_r = np.sum(integrand_inner, axis=1)

            integrand_outer = self.w_outer * gg_resc_outer * I_r
            Re_Jc_int = np.sum(integrand_outer)
            
            # Charged normalization: The eta scaling analytically cancels out, leaving (4 / alpha_c)
            Re_Jc = - (4.0 / self.inter.alpha_c) * Re_Jc_int

            overlap_gf_resc = np.sum(self.w_outer * gf_resc_outer)
            Im_Jc_resc = overlap_gf_resc**2
            
            if scaled:
                return Re_Jc, Im_Jc_resc
            C_l_mpmath = float(mp.re(mp.coulombc(self.inter.l, eta)))
            Im_Jc = - (2.0 * self.inter.M_R / k) * (C_l_mpmath**2) * (eta**(-2 * self.inter.l - 2)) * Im_Jc_resc

            return Re_Jc, Im_Jc


    def _neutral_gaussian_K(self, E, strength, digits):
        """Analytic neutral Gaussian principal value in momentum space.

        For x = (k R)^2, B_0 = sqrt(pi) Dawson(sqrt(x))/sqrt(x).
        Polynomial division under the Gaussian integral gives
        B_(j+1) = x B_j - Gamma(j+1/2)/2. The hypergeometric expression
        avoids a removable singularity at threshold.
        """
        with mp.workdps(digits):
            L = self.inter.l
            R = mp.mpf(float(self.inter.R))
            x = 2 * mp.mpf(float(self.inter.M_R)) * float(E) * R**2
            b = mp.sqrt(mp.pi) * mp.hyp1f1(1, mp.mpf("1.5"), -x)
            for j in range(L + 1):
                b = x * b - mp.gamma(j + mp.mpf("0.5")) / 2
            return float(-2 * mp.exp(x) * (1 / mp.mpf(float(strength)) - b)
                         / (mp.pi * R**(2 * L + 1)))

    def _charged_series_K(self, E, strength, radius, n):
        """Integrate the interpolated products analytically at positive energy.

        A cosine transform gives the Chebyshev coefficients on the roots
        grid. The primitive of gF is zero at the origin. For the outer
        integral use the unweighted moments of T_j, zero for odd j and
        2/(1-j**2) for even j. This avoids a second quadrature and a
        least-squares solve when cancellation limits the triangular rule.
        """
        from scipy.fft import dct
        ch = np.polynomial.chebyshev
        k = np.sqrt(2. * self.inter.M_R * E)
        a = self.inter.M_R * self.inter.alpha_c
        eta = a / k
        L = self.inter.l
        half = self.inter.R * radius / 2.
        r = half * (1 + ch.chebpts1(n))
        f, g = fast_fg_rescaled_ufunc(L, eta, k * r)

        def coefficients(y):
            product = self.inter.reduced_form_factor_ir_wo_wts(r) * np.asarray(y, float)
            u = dct(product[::-1], type=2) / n
            u[0] /= 2
            return u

        primitive = ch.chebint(coefficients(f), lbnd=-1., scl=half)
        product = ch.chebmul(coefficients(g), primitive)
        j = np.arange(0, len(product), 2)
        integral = half * np.dot(product[::2], 2. / (1. - j * j))
        real = -4 * integral / self.inter.alpha_c
        overlap = ch.chebval(1., primitive)
        H = self._compute_ERE_parameters(k, eta)[1]
        df = math.prod(range(2 * L + 1, 0, -2))
        factor = -df**2 * a**(2 * L + 2) / (2 * self.inter.M_R * overlap**2)
        return float(factor * (1 / strength - real) + H)

    def converged_K(self, E, lambda_coup, *, tol=1e-11, max_steps=5):
        """Return K and a record of independent mesh and radius checks.

        The initial radius bounds the relative L2 norm of the discarded
        Gaussian form factor by machine epsilon. Below threshold the regular
        solution grows exponentially, so allow for the displaced Gaussian.
        Compare K at fixed radius under mesh refinement, then at fixed mesh
        under domain extension. The tolerance applies to K in range units,
        with a unit absolute scale near zeros. Differences are convergence
        diagnostics, not statistical uncertainty estimates.
        """
        inter = self.inter
        if not (np.isfinite(E) and np.isfinite(lambda_coup) and lambda_coup != 0
                and 0 < tol < 1 and max_steps >= 1):
            raise ValueError("Require finite energy, finite nonzero strength, 0 < tol < 1 and max_steps >= 1")
        kr = np.sqrt(2 * inter.M_R * abs(E)) * inter.R
        radius = np.sqrt(ss.gammainccinv(inter.l + 1.5, np.finfo(float).eps**2))
        if E < 0:
            radius += kr
        n = max(80, int(np.ceil(kr * (radius + 1))) + 32)
        unit = inter.R ** (-2 * inter.l - 1)

        def evaluate(r, count):
            grid = FreeSpaceSolver(inter, r_max_factor=r, N_GL=count, N_cheb=count)
            value = grid.extract_effective_range_function(E, lambda_coup)
            if not np.isfinite(value):
                raise ArithmeticError(f"Nonfinite separable K at E={E:g} fm^-1, L={inter.l}, "
                                      f"r_max/R={r:g}, nodes={count}")
            return float(value)

        def analytic():
            coarse = self._neutral_gaussian_K(E, lambda_coup, 40)
            value = self._neutral_gaussian_K(E, lambda_coup, 65)
            if np.isfinite(value) and abs(value - coarse) <= tol * max(unit, abs(value)):
                return value, dict(method="neutral-analytic", radius_factor=None, nodes=None,
                                   radial_change=None, mesh_change=None, steps=0)
            raise ArithmeticError(f"Neutral Gaussian K is unresolved at E={E:g} fm^-1")

        if E == 0 and inter.alpha_c == 0:
            return analytic()
        initial_radius, initial_nodes = radius, n
        estimates = []
        for step in range(max_steps):
            fine = (5 * n + 3) // 4
            if fine > 400:
                break
            outer = radius + 1
            inner_value = evaluate(radius, fine)
            coarse_value = evaluate(outer, n)
            value = evaluate(outer, fine)
            estimates.extend((value, inner_value, coarse_value))
            scale = max(abs(value), unit)
            radial = abs(value - inner_value) / scale
            mesh = abs(value - coarse_value) / scale
            if max(radial, mesh) <= tol:
                # Cancellation can produce accidental agreement on adjacent grids.
                # For repulsive Coulomb scattering also check an independent
                # integration of the Chebyshev interpolant on this domain.
                if E > 0 and inter.alpha_c > 0:
                    check = self._charged_series_K(E, lambda_coup, outer, fine)
                    if not np.isfinite(check) or abs(check - value) > tol * scale:
                        # Continue refining before the independent series check below.
                        n = fine
                        continue
                return value, dict(method="quadrature", radius_factor=float(outer), nodes=fine,
                                   radial_change=radial, mesh_change=mesh, steps=step + 1)
            if radial > tol:
                radius = outer
            if mesh > tol:
                n = fine
        # Oscillatory overlaps can lose relative precision at large kR.
        if inter.alpha_c == 0 and E > 0:
            return analytic()
        if E > 0 and inter.alpha_c > 0 and estimates:
            # Recheck the original domain and resolution independently.
            outer = initial_radius + 1
            fine = (5 * initial_nodes + 3) // 4
            def series(r, count):
                return self._charged_series_K(E, lambda_coup, r, count)
            value = series(outer, fine)
            scale = max(abs(value), unit)
            radial = abs(value - series(initial_radius, fine)) / scale
            mesh = abs(value - series(outer, initial_nodes)) / scale
            cross = min(abs(value - v) for v in estimates) / scale
            if np.all(np.array([radial, mesh, cross]) <= tol):
                return value, dict(method="charged-series", radius_factor=float(outer), nodes=fine,
                                   radial_change=radial, mesh_change=mesh, steps=len(estimates) // 3)
        raise ArithmeticError(f"Separable K did not converge at E={E:g} fm^-1, L={inter.l}, "
                              f"R={inter.R:g} fm, r_max/R={radius:g}, nodes={n}, tol={tol:g}. "
                              "Check the energy, form factor and precision with explicit grids.")

    def extract_effective_range_function(self, E, lambda_coup):
        """
        Extracts the generalized Effective Range Function K(E).
        Implements the exact analytical continuation of the Blatt-Jackson ERE 
        for arbitrary partial waves, handling both neutral and charged conventions.

        Below threshold (E < 0) K(E) remains a legitimate real-analytic object
        and is used as CALIBRATION data; only phase shifts are restricted to
        E > 0.  Neutral E<0 goes through the k -> i*kappa continuation of
        Re/Im_Jc; charged E<0 uses the closed form of
        docs/BELOW_THRESHOLD_CHARGED_ERE.md (Whittaker solutions, C_L cancelled
        analytically). Adaptive mode checks both domain and resolution.
        """
        if self.automatic:
            return self.converged_K(E, lambda_coup)[0]
        if E == 0 and self.inter.alpha_c == 0:
            return self._neutral_gaussian_K(0., lambda_coup, 40)
        if E <= 0 and self.inter.alpha_c != 0:
            return self._K_below_threshold_charged(E, lambda_coup)

        if E > 0 and self.inter.alpha_c != 0:
            # Near threshold both the barrier factor and Im[J_c] can
            # underflow. Combine them analytically using k eta = M_R alpha_c.
            L = self.inter.l
            a = self.inter.M_R * self.inter.alpha_c
            k = np.sqrt(2 * self.inter.M_R * E)
            C_scale, H_term = self._compute_ERE_parameters(k, a / k)
            if C_scale < np.finfo(float).tiny:
                real, overlap2 = self._compute_Jc_components(E, scaled=True)
                df = math.prod(range(2 * L + 1, 0, -2))
                factor = -df**2 * a**(2 * L + 2) / (2 * self.inter.M_R * overlap2)
                return factor * (1 / lambda_coup - real) + H_term

        Re_Jc, Im_Jc = self._compute_Jc_components(E)
        cot_delta = (1.0 - lambda_coup * Re_Jc) / (lambda_coup * Im_Jc)
        
        k = np.sqrt(2.0 * self.inter.M_R * E) if E > 0 else np.sqrt(2.0 * self.inter.M_R * abs(E))
        
        if self.inter.alpha_c == 0.0:
            # Strictly Neutral System.  Below threshold (E<0), continue k -> i*kappa
            # so K = (i*kappa)^{2L+1} cot d pairs with the continued Re/Im_Jc; the
            # result is real-analytic across E=0.  Return the real part (Im ~ 0).
            if E < 0:
                k_c = 1j * k
                return float(np.real((k_c ** (2 * self.inter.l + 1)) * cot_delta))
            return (k ** (2 * self.inter.l + 1)) * cot_delta
        else:
            # Charged System: TCF-BERW Generalized Blatt-Jackson ERE
            return C_scale * cot_delta + H_term
