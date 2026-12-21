"""Background pole sums of the trap + point-Coulomb Hamiltonian (no short-range interaction).

U0(E) = - sum_i R_i / (E - E_i) (E / E_i)^(L+2) over the first N_max + 1 = 151 poles (n = 0..N_max): E_i are the trapped levels with
point Coulomb only, R_i their residues (from the wave function at the origin).  Neutral: closed form (exact_U_BERW).
Charged: E_i by Lagrange-mesh diagonalisation, converged in mesh size, residues refined by ODE shooting.
Used through tcf_berw.background (which adds the on-disk cache).  Natural units (fm^-1)."""
import numpy as np
from mpmath import mp
from .lagrange_mesh import  LagrangeMesh
import scipy.special as ss
from .Constants import  hbarc

# In-session cache of converged numeric poles, keyed by (M_R, omega, L, R, alpha_c, residue method, tol).  A run
# converged at N_max = K has all poles 0..K converged (the test tracks the maximum relative shift), so a request with
# N_max <= K is served by slicing the stored poles; a larger request converges anew at its own N_max (the matrix size
# needed grows with N_max, so a smaller run is never sliced upward).  Only the converged poles 0..K are stored.
_POLE_CACHE = {}


def normalize_residue_method(interaction, residue_method="auto"):
    """Return the effective, cache-safe residue method.

    Charged regular solutions have the Frobenius form

        u(r) = r^(L+1) [1 + M_R alpha_c r/(L+1) + O(r^2)].

    A start without the linear term shifts every charged residue coherently by
    ~1e-4, so ``ode_ls`` requests are upgraded to ``ode_ls_coulomb`` whenever
    alpha_c != 0.  The uncorrected start (``ode_ls_legacy``) and the near-origin
    ``polyfit`` intercept are not available (ValueError).
    """
    method = "auto" if residue_method is None else str(residue_method)
    charged = bool(float(getattr(interaction, "alpha_c", 0.0)))
    if method == "auto":
        return "ode_ls_coulomb" if charged else "ode_ls"
    if method == "ode_ls" and charged:
        return "ode_ls_coulomb"
    removed = {"ode_ls_legacy": "the uncorrected charged Frobenius start (~1.1e-4 "
                                 "residue bias); use 'ode_ls_coulomb'",
               "polyfit": "the near-origin polynomial intercept (~7% error at L=4); "
                          "use 'ode_ls'/'ode_ls_coulomb'"}
    if method in removed:
        raise ValueError(
            f"residue_method={method!r} is unsupported: {removed[method]}. "
            f"See docs/NUMERICS.md.")
    allowed = {"ode_ls", "ode_ls_coulomb", "analytic", "ode_shoot"}   # ode_shoot: see _residue_shoot
    if method not in allowed:
        raise ValueError(f"unsupported residue_method={method!r}; choose one of {sorted(allowed)}")
    return method

def _pole_cache_key(interaction, tol, residue_method):
    return (round(float(interaction.M_R), 12),
            round(float(interaction.omega), 12), int(interaction.l),
            round(float(interaction.R), 12),
            round(float(interaction.alpha_c), 12), str(residue_method), float(tol))


def _residue_ode_ls(M_R, omega, L, alpha_c, E_n, r_mesh, u_mesh,
                    r0=1e-4, verbose=False,
                    coulomb_corrected_start=False):
    """Robust HO/Coulomb-HO background residue via ODE shape + LS amplitude match.

    The TCF-BERW residue is  c_nL^2 * (1/2M_R) * [(2L+1)!!]^2, where c_nL is the r->0
    intercept of the NORMALISED background eigenfunction u_n(r)/r^(L+1).  The
    Lagrange-mesh eigenvector is already normalised (<u|u>=1, exact under the mesh
    Gauss quadrature) but its near-origin points suffer 0/0 (~r^{L+1}) cancellation
    -> the legacy polyfit-at-origin is ~7% wrong at L=4 and worse on fine meshes.

    Instead:
      1. build a UNIT-INTERCEPT background shape S(r) by integrating the radial ODE
             u'' = [L(L+1)/r^2 + 2 M_R (V_bg(r) - E_n)] u
         OUTWARD from a TINY r0 with the Frobenius start u ~ r^(L+1) (=> S/r^(L+1)->1
         as r->0).  V_bg = trap + centrifugal + Coulomb (NO short-range potential).
      2. the true eigenfunction is u_n = A * S with A the intercept c_nL.  Solve A by
         LEAST SQUARES over SEVERAL matching points in a clean mid-r window (flat
         u/S), which turns one exact equation into a stable over-constrained fit:
             A = sum(S_i u_i) / sum(S_i^2),   stability = std(u_i/S_i)/|median|.
      3. residue = A^2 * (1/2M_R) * [(2L+1)!!]^2.

    Returns (residue, stability, n_match_pts).  Verified vs analytic HO: neutral L=2
    ~2e-8, L=4 ~5e-7 (legacy polyfit ~7e-2 at L=4).
    """
    from scipy.integrate import solve_ivp
    b = 1.0 / np.sqrt(M_R * omega)
    dfac = np.prod(np.arange(2 * L + 1, 0, -2)) if L > 0 else 1.0

    def _Vbg(r):
        v = 0.5 * M_R * omega**2 * r**2 + L * (L + 1) / (2.0 * M_R * r**2)
        if alpha_c:
            v = v + alpha_c / r
        return v

    def _shape(r_eval):
        rhs = lambda r, y: [y[1], (2.0 * M_R * (_Vbg(r) - E_n)) * y[0]]
        if coulomb_corrected_start and alpha_c:
            c1 = M_R*alpha_c/(L+1)
            y0 = [r0**(L+1)*(1.0+c1*r0),
                  r0**L*((L+1)+(L+2)*c1*r0)]
        else:
            y0 = [r0**(L + 1), (L + 1) * r0**L]
        sol = solve_ivp(rhs, [r0, r_eval[-1]], y0, method="DOP853",
                        rtol=1e-12, atol=1e-20, dense_output=True)
        return sol.sol(r_eval)[0]

    # clean matching window: inside the classical turning point, above ~0.6 b
    r_tp = b * np.sqrt(max(2.0 * (E_n / omega), 1.0))
    lo, hi = 0.6 * b, min(2.5 * b, 0.7 * r_tp)
    if hi <= lo:
        hi = 1.2 * lo
    sel = (r_mesh > lo) & (r_mesh < hi)
    if np.count_nonzero(sel) < 4:                     # widen if too few points
        sel = (r_mesh > 0.4 * b) & (r_mesh < 3.0 * b)
    r_i = r_mesh[sel]
    u_i = u_mesh[sel]
    order = np.argsort(r_i)
    r_i, u_i = r_i[order], u_i[order]

    S_i = _shape(r_i)
    A = np.sum(S_i * u_i) / np.sum(S_i * S_i)         # LS amplitude (over-constrained)
    ratios = u_i / S_i
    stab = float(np.std(ratios) / abs(np.median(ratios)))
    return float(A**2 * (1.0 / (2.0 * M_R)) * dfac**2), stab, int(len(r_i))


SHOOT_E_MAX_MEV = 150.0   # poles above this keep their mesh (ode_ls_coulomb) residue; see _residue_shoot


def _residue_shoot(M_R, omega, L, alpha_c, E_guess, rtol=1e-13):
    """Background (trap + centrifugal + point Coulomb) pole E_n and residue from ODEs alone.

    The mesh-eigenvector route (_residue_ode_ls) matches an ODE shape to the Lagrange-mesh eigenvector and is
    limited by that eigenvector's accuracy (~2e-8 at L=2 vs analytic HO); a coherent 1e-8 residue error scales the
    pole part of U0 and survives calibration as dK = eps (K_app - K_cal) (the floor of a charged extraction).
    Here:  (1) E_n refined by the root of the normalised Wronskian of the regular (Frobenius start with the
    Coulomb linear term) and decaying solutions at the outer turning point r_m;  (2) with S the UNIT-INTERCEPT
    regular solution (S / r^{L+1} -> 1) and u_i the decaying one scaled to S at r_m, the normalised eigenfunction
    is S / sqrt(N), N = int_0^rm S^2 + int_rm^inf u_i^2 (accumulated as ODE components), so the intercept is
    A = N^{-1/2} and the residue is A^2 [(2L+1)!!]^2 / (2 M_R).  Returns (E_n, residue)."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq
    dfac = float(np.prod(np.arange(2 * L + 1, 0, -2))) if L > 0 else 1.0
    b = 1.0 / np.sqrt(M_R * omega); r0 = 1e-6; c1 = M_R * alpha_c / (L + 1)
    kw = dict(method="DOP853", rtol=rtol, atol=1e-300)

    def f(E):
        def rhs(r, y):
            q = L * (L + 1) / (r * r) + 2.0 * M_R * (0.5 * M_R * omega ** 2 * r * r + alpha_c / r - E)
            return [y[1], q * y[0], y[0] * y[0]]
        return rhs

    def solve(E):
        with np.errstate(over="ignore", invalid="ignore"):   # scipy's first-step estimate overflows at atol = 1e-300
            return _solve(E)

    def _solve(E):
        r_m = np.sqrt(max(2.0 * E / (M_R * omega ** 2), 4.0 * b * b))
        r_max = r_m + 10.0 * b
        yo = solve_ivp(f(E), (r0, r_m), [r0 ** (L + 1) * (1 + c1 * r0), r0 ** L * ((L + 1) + (L + 2) * c1 * r0), 0.0], **kw).y[:, -1]
        kap = np.sqrt(max(2.0 * M_R * (0.5 * M_R * omega ** 2 * r_max ** 2 - E), 1e-30))
        yi = solve_ivp(f(E), (r_max, r_m), [1e-150, -kap * 1e-150, 0.0], **kw).y[:, -1]
        return yo, yi

    def wr(E):
        yo, yi = solve(E)
        return (yo[0] * yi[1] - yo[1] * yi[0]) / (np.hypot(yo[0], yo[1]) * np.hypot(yi[0], yi[1]))

    d = 1e-8 * abs(E_guess) + 1e-14
    fa, fb = wr(E_guess - d), wr(E_guess + d); k = 0
    while fa * fb > 0 and k < 6:
        d *= 10.0; fa, fb = wr(E_guess - d), wr(E_guess + d); k += 1
    if fa * fb > 0:
        raise RuntimeError(f"_residue_shoot: no bracket around E={E_guess:.6e}")
    E = brentq(wr, E_guess - d, E_guess + d, xtol=1e-18, rtol=1e-15, maxiter=200)
    yo, yi = solve(E)
    s = yo[0] / yi[0]
    N = yo[2] + s * s * (-yi[2])          # inward accumulation runs from r_max down to r_m -> negative
    return float(E), float(dfac ** 2 / (2.0 * M_R) / N)


def exact_U_BERW(E, w_trap, mass_R, L):
    """Analytic BERW function of a neutral system (natural units: E, w_trap, mass_R in fm^-1; result in fm^-(2L+1)),

        U_BERW(E) = (-1)^(L+1) (2/b)^(2L+1) Gamma((2L+3)/4 - E/(2w)) / Gamma((1-2L)/4 - E/(2w)),   b = (mass_R w)^(-1/2),

    with poles at the oscillator levels E_n = (2n + L + 3/2) w. The default neutral extraction evaluates
    this function at the trapped levels. The calibration-based method uses U0 plus the interpolated
    correction instead. Verified against the exact K of the R = 1 fm calibration at its
    trapped levels: the difference is the trap contamination and vanishes as omega -> 0 for L = 0..4.
    """
    b_ho = 1.0 / np.sqrt(mass_R * w_trap)
    arg_num = (L + 1.5 - (E / w_trap)) / 2.0
    arg_den = (-L + 0.5 - (E / w_trap)) / 2.0
    prefactor = ((-1)**(L + 1) * (2**(2*L + 1))) / (b_ho**(2*L + 1) )
    
    val = prefactor * ss.gamma(arg_num) * ss.rgamma(arg_den) 
    return val

    
class BackgroundU0Calculator:
    """
    Calculates the truncated background quantization function U_0(E).
    U_0(E) =  U_0^{free}(E)  - U_0^{trap}(E)
    """
    def __init__(self, interaction, N_max, rtol_for_poles = 1.e-14,
                 pole_mode="numeric", residue_method="auto", poles=None, shoot_max_MeV=SHOOT_E_MAX_MEV):
        """
        pole_mode : how the background poles (E_n) and residues are obtained.
            "numeric"  -- diagonalise the background Hamiltonian on a Lagrange
                          mesh and infer residues from the eigenfunctions.  The ONLY
                          option for the charged case (harmonium has no general
                          closed form -- see TCF-BERW paper: the Coulomb wave function
                          makes the analytic pole/residue analysis intractable).
        residue_method : how the numeric residue intercept c_nL is extracted from
            each mesh eigenfunction (numeric / numeric_cached pole_mode only).
            "auto" -- production default: ``ode_ls`` for neutral and the corrected
                         ``ode_ls_coulomb`` Frobenius start for charged systems.
            "ode_ls"  -- integrate the background radial ODE outward from a
                         tiny r0 with the Frobenius start u~r^(L+1) to build a
                         unit-intercept shape S(r), then least-squares match its
                         amplitude to the mesh eigenfunction in a clean mid-r window.
                         For charged systems this name is normalized to
                         ``ode_ls_coulomb`` and includes the required linear term.
                         Robust at all L (neutral L=4 ~5e-7 vs analytic).
            "ode_shoot" -- the mesh stage as ode_ls_coulomb, then E_n and residues
                         refined by ODE shooting below SHOOT_E_MAX_MEV (_residue_shoot).
            "analytic" -- exact 3D harmonic-oscillator poles and residues (NEUTRAL
                          only, alpha_c==0).  E_n = (2n+L+3/2) w exactly; the
                          residue uses the closed-form HO normalisation
                          N_nL^2 = 2 n! / (b^{2L+3} Gamma(n+L+3/2)),  b=1/sqrt(M_R w).
                          Exact and instantaneous; use it for the neutral testbed
                          and as a regression check on the numeric path.
        The two paths agree to the numeric residue-extrapolation floor
        (L=0: ~1e-10 ; L=2: ~1e-6 ; L=3: ~1e-3 at high poles), which is exactly
        the diagnostic the neutral testbed provides before the same numerics are
        trusted in the charged case.
        """
        self.inter = interaction
        self.N_max = N_max
        self.pole_mode = pole_mode
        self.shoot_max_MeV = float(shoot_max_MeV)
        self.residue_method = normalize_residue_method(interaction, residue_method)

        # Calculate the cutoffs as halfway between N_max and N_max + 1
        E_Nmax = (2.0 * self.N_max + self.inter.l + 1.5) * self.inter.omega
        E_Nmax_plus_1 = (2.0 * (self.N_max + 1) + self.inter.l + 1.5) * self.inter.omega
        
        self.E_cut = 0.5 * (E_Nmax + E_Nmax_plus_1)
        self.p_cut = np.sqrt(2.0 * self.inter.M_R * self.E_cut)
        if poles is not None:
            # Inject externally cached poles (E_n, residue) -- skip the expensive
            # diagonalisation entirely.  Poles depend only on (omega,L,alpha_c,
            # N_max,residue_method), so a disk cache keyed on those is reused
            # across every potential and mu.  Caller guarantees the key.
            E_n, res = poles
            self.E_n_list = np.asarray(E_n, float)[:self.N_max + 1]
            self.residue_list = np.asarray(res, float)[:self.N_max + 1]
        elif pole_mode == "analytic":
            self.E_n_list, self.residue_list = self.analytic_HO_poles()
        elif pole_mode == "numeric":
            self.E_n_list, self.residue_list = self.get_mesh_HO_poles(
                N_mesh=None, r_box=None, rtol=rtol_for_poles)
        elif pole_mode == "numeric_cached":
            self.E_n_list, self.residue_list = self._cached_numeric_poles(
                rtol=rtol_for_poles)
        else:
            raise ValueError(
                f"pole_mode must be 'numeric', 'numeric_cached' or 'analytic', "
                f"got {pole_mode!r}")

    def _cached_numeric_poles(self, rtol):
        """Serve converged numeric poles from the in-session cache.

        Slice DOWN if the request is within the cached high-water N_max;
        otherwise run ONE auto-converge at the requested N_max (which
        auto-sizes the matrix), store the converged poles, and raise the
        high-water mark (accretion).  Never slices upward from a matrix
        sized for a smaller N_max -- that would return box-corrupted top
        poles (see the module cache note).
        """
        key = (_pole_cache_key(self.inter, rtol, self.residue_method), self.shoot_max_MeV)
        ent = _POLE_CACHE.get(key)
        need = self.N_max + 1
        if ent is not None and ent["K"] + 1 >= need:
            # downward slice of an already-converged, larger (or equal) run
            return ent["E_n"][:need].copy(), ent["residue"][:need].copy()
        # accrete: converge at THIS N_max (matrix auto-sized to it), then store
        E_n, res = self.get_mesh_HO_poles(N_mesh=None, r_box=None, rtol=rtol)
        _POLE_CACHE[key] = dict(E_n=np.asarray(E_n), residue=np.asarray(res),
                                K=self.N_max, tol=rtol)
        return E_n, res
        
    def analytic_HO_poles(self):
        """
        EXACT 3D harmonic-oscillator background poles and TCF-BERW residues (neutral
        case, alpha_c == 0).  No diagonalisation, no r->0 extrapolation.

        Pole energies:  E_n = (2n + L + 3/2) w,  n = 0..N_max.
        Reduced radial wavefunction (u = r R):
            u_nL(r) = N_nL r^{L+1} e^{-r^2/2b^2} L_n^{(L+1/2)}(r^2/b^2),
            N_nL^2  = 2 n! / ( b^{2L+3} Gamma(n+L+3/2) ),   b = 1/sqrt(M_R w).
        The TCF-BERW residue is c_nL^2 * (1/2M_R) * [(2L+1)!!]^2, where c_nL is the
        r->0 intercept of u_nL/r^{L+1}:
            c_nL = N_nL * L_n^{(L+1/2)}(0) = N_nL * binom(n+L+1/2, n).
        Matches the numeric pole finder to the numeric residue-extrapolation
        floor across L (verified L=0..3).  The b^{2L+3} exponent (NOT b^3) is the
        L-dependent factor -- dropping the b^{2L} piece rescales every residue by
        b^{2L} and changes the normalization of the numerical residues.
        """
        from scipy.special import gammaln, eval_genlaguerre
        if self.inter.alpha_c != 0.0:
            raise NotImplementedError(
                "analytic_HO_poles is neutral-only (alpha_c==0).  The charged "
                "harmonium problem has no general closed-form pole/residue "
                "(TCF-BERW paper: the Coulomb wave function makes the analytic "
                "analysis intractable) -- use pole_mode='numeric'.")
        L = self.inter.l
        M_R = self.inter.M_R
        w = self.inter.omega
        b = 1.0 / np.sqrt(M_R * w)
        double_factorial = np.prod(np.arange(2 * L + 1, 0, -2)) if L > 0 else 1.0
        mult = double_factorial ** 2
        mass_scaling = 1.0 / (2.0 * M_R)

        n = np.arange(self.N_max + 1)
        E_n = (2.0 * n + L + 1.5) * w
        # log-normalisation to stay stable at large n
        ln_N2 = np.log(2.0) + gammaln(n + 1) - (2 * L + 3) * np.log(b) \
            - gammaln(n + L + 1.5)
        Ln0 = eval_genlaguerre(n, L + 0.5, 0.0)          # = binom(n+L+1/2, n)
        c_nL_sq = np.exp(ln_N2) * Ln0 ** 2
        residues = c_nL_sq * mass_scaling * mult
        return E_n, residues

    def get_mesh_HO_poles(self, N_mesh=None, r_box=None, rtol=1e-6,
                          r_grow_b=4.0, max_r_iter=8, verbose=False):
        """
        Diagonalizes the background Hamiltonian to extract E_n and residues.
        Residue is proportional to |u_n(r)/r^{L+1}|^2 as r->0.

        Converges RIGOROUSLY in BOTH the mesh dimension N_mesh AND the box size
        r_box.  The N_max-th background pole is a high oscillator state whose
        classical turning point can exceed the naive r_box estimate; a fixed
        r_box would certify mesh convergence while leaving the top poles
        corrupted by the box wall.  Because U_0 sums over all poles, a corrupted
        top pole leaks into U_0 -- and hence U_corr -- at every energy, including
        low Q_E (doubling r_box at p_cut = 5 fm^-1 lowered the low-Q_E U_corr
        residual from 1.4% to 0.03%).  Since a fixed N_max drives large omega to
        large p_cut (p_cut ~ sqrt(omega)), this convergence is essential there.
        """
        # 1. Auto-calculate safe STARTING r_box if None
        b_ho = 1.0 / np.sqrt(self.inter.M_R * self.inter.omega)
        if r_box is None:
            # Classical turning point for the highest required state (N_max)
            E_ho_max = (2.0 * self.N_max + self.inter.l + 1.5) * self.inter.omega
            r_tp = np.sqrt(2.0 * E_ho_max / (self.inter.M_R * self.inter.omega**2))
            r_box = r_tp + 6.0 * b_ho

        mass_scaling = 1.0 / (2.0 * self.inter.M_R)
        L = self.inter.l
        double_factorial = np.prod(np.arange(2 * L + 1, 0, -2)) if L > 0 else 1.0
        ddtt_multiplier = double_factorial**2

        def _compute_poles(N, rb):
            mesh = LagrangeMesh(N_mesh=N, a_match=rb, M_R=self.inter.M_R)
            
            # Construct unperturbed background Hamiltonian
            H_bg = self.inter.background_potential_matrix(mesh.r_ir_wo_wts) + mesh.T_kin_ir_jc
            evals, evecs = np.linalg.eigh(H_bg)
            
            E_n_list = evals[:self.N_max + 1]
            residue_list = []

            r_vals = mesh.r_ir_wo_wts
            om, ac = self.inter.omega, self.inter.alpha_c
            residue_method = getattr(self, "residue_method", "ode_ls")
            if residue_method == "ode_shoot":          # mesh stage as ode_ls_coulomb; refined in _shoot_refine
                residue_method = "ode_ls_coulomb"
            if residue_method not in ("ode_ls", "ode_ls_coulomb"):
                # only the ODE-shape methods give residues on the numeric pole path
                raise ValueError(
                    f"residue_method={residue_method!r} cannot produce residues on "
                    f"the NUMERIC pole path (expected 'ode_ls' or 'ode_ls_coulomb'). "
                    f"For exact HO poles and residues use pole_mode='analytic' "
                    f"together with residue_method='analytic' (neutral only).")

            for n in range(self.N_max + 1):
                # Physical wavefunction u(r) = evec / sqrt(a * w_i)
                u_n = evecs[:, n] / np.sqrt(mesh.a * mesh.w_ir_wo_wts)


                # ODE-shape + least-squares amplitude match: exact to ~5e-7 at
                # L=4, where a polynomial intercept gives a relative error of about 0.07.
                res, _stab, _npts = _residue_ode_ls(
                    self.inter.M_R, om, L, ac, float(E_n_list[n]),
                    r_vals, u_n,
                    coulomb_corrected_start=(
                        residue_method == "ode_ls_coulomb"))
                residue_list.append(res)

            return np.array(E_n_list), np.array(residue_list)

        # 2. Single-shot calculation if N_mesh is specified (caller takes control)
        def _shoot_refine(E_n, res):
            if getattr(self, "residue_method", "") != "ode_shoot":
                return E_n, res
            from .Constants import hbarc as _hb
            E_n = np.array(E_n, float).copy(); res = np.array(res, float).copy()
            for n in range(len(E_n)):
                if E_n[n] * _hb > self.shoot_max_MeV:
                    break
                E_n[n], res[n] = _residue_shoot(self.inter.M_R, self.inter.omega, L, self.inter.alpha_c, float(E_n[n]))
            return E_n, res

        if N_mesh is not None:
            return _shoot_refine(*_compute_poles(N_mesh, r_box))

        # 3. Auto-convergence in BOTH N_mesh and r_box if N_mesh is None.
        #
        # The pole truncation and mesh dimension are independent parameters.
        #   * self.N_max  -- the POLE-SUMMATION cutoff (physics regulator; how
        #                    many HO poles are kept -> sets p_cut).
        #   * current_N   -- the LAGRANGE-MESH DIMENSION (numerics; size of the
        #                    matrix diagonalized to obtain those poles).
        # The mesh must resolve the N_max-th oscillator state (~N_max nodes), so
        # the mesh window scales multiplicatively with N_max.  The BOX must
        # extend beyond the N_max-th pole's turning point; we grow it until the
        # poles stop moving.  We track the MAX relative shift (not the mean,
        # which would dilute a few corrupted top poles).

        # --- inner loop: converge N_mesh at a FIXED r_box ---------------------
        def _converge_Nmesh(rb):
            start_N = max(100, int(1.3 * self.N_max) + 50)
            end_N   = max(start_N + 500, int(3.0 * self.N_max) + 200)
            step    = max(50, (end_N - start_N) // 12)
            prev_E = None; last = None; md = np.inf
            for current_N in range(start_N, end_N + 1, step):
                E_n, res = _compute_poles(current_N, rb)
                last = (E_n, res)
                if prev_E is not None:
                    md = np.max(np.abs((E_n - prev_E) / E_n))
                    if md < rtol:
                        return E_n, res, current_N, md
                prev_E = E_n
            return last[0], last[1], end_N, md

        # --- outer loop: grow r_box until poles stop moving ------------------
        # Convergence is tracked on the pole ENERGIES (max relative shift).  The
        # r->0 residues of the highest few poles are near-zero and contribute
        # negligibly to U_0 = sum residue/(E-E_n), so demanding tight RELATIVE
        # residue convergence on them is the wrong criterion (it never settles
        # and would force endless box growth).  Energy-tracking is sufficient for
        # the fixed-N_max / floor-p_cut scheme: verified low-Q_E U_corr residual
        # 0.078% (omega=1) -> 0.0000% (omega>=6) across the physical omega grid.
        prev_E = None; result = None; N_used = None; md_mesh = np.inf
        for r_iter in range(int(max_r_iter)):
            E_n_list, residue_list, N_used, md_mesh = _converge_Nmesh(r_box)
            if prev_E is not None:
                md_box = np.max(np.abs((E_n_list - prev_E) / E_n_list))
                if md_box < rtol:
                    if verbose:
                        print(f"    [Background poles: mesh+box converged] "
                              f"r_box={r_box:.1f} fm (N_mesh={N_used}), "
                              f"box rel.diff={md_box:.2e}, mesh rel.diff={md_mesh:.2e}, "
                              f"N_max={self.N_max}")
                    if not md_mesh < rtol:
                        from ..alerts import warn
                        warn(f"background poles: N_mesh not converged to rtol={rtol:g} (last rel.diff={md_mesh:.1e}, "
                             f"N_mesh={N_used}, omega={self.inter.omega:.5f} fm^-1); the box test compared two "
                             f"meshes of the same resolution, so the poles may be inaccurate.")
                    return _shoot_refine(E_n_list, residue_list)
            prev_E = E_n_list
            result = (E_n_list, residue_list)
            r_box += r_grow_b * b_ho

        raise RuntimeError(
            f"Background poles did NOT converge in r_box to rtol={rtol:g} for "
            f"N_max={self.N_max} (omega={self.inter.omega:.5f}, r_box={r_box:.1f} fm, "
            f"max_r_iter={max_r_iter}): last mesh rel.diff = {md_mesh:.2e}. "
            f"Raise max_r_iter or lower N_max/p_cut. "
            f"[N_max is the pole cutoff; N_mesh is the matrix dimension -- they differ.]")
    

    # ------------------------------------------------------------------
    # Subtracted trap sum U_0^sub(E; E0, mu).  Per pole, the Taylor subtraction in E about E0 to degree mu leaves the
    # exact remainder  1/(E - E_i) ((E - E0)/(E_i - E0))^(mu+1);  the subtracted polynomial is absorbed into U_corr by
    # the calibration.  The remainder vanishes like (E - E0)^(mu+1) at E -> E0, so it is finite for any mu >= 0; the
    # threshold non-analyticity lives in the free part, which the calibration carries.  mu defaults to L + 1
    # (System.mu); E0 must not coincide with a background level.
    # ------------------------------------------------------------------
    def _mu_default(self, mu):
        return int(self.inter.l) + 1 if mu is None else int(mu)

    def compute_U0_trap_sub(self, E, E0=0.0, mu=None):
        """
        Subtracted trap sum:
            sum_i R_i/(E - E_i) * ((E - E0)/(E_i - E0))^{mu+1}
        mu defaults to L+1.  E0 in the same (natural) units as E; must not
        coincide with any background level E_i.
        """
        mu = self._mu_default(mu)
        Ei = self.E_n_list
        Ri = self.residue_list
        denom = (Ei - E0)
        tail = ((E - E0) / denom) ** (mu + 1)
        return np.sum(Ri / (E - Ei) * tail)


    # ------------------------------------------------------------------
    # The background U_0 of the quantization condition K(E) = U_0(E) + U_corr is U_0 = -U^trap_sub.  The sign is
    # applied here only, so that no caller negates compute_U0_trap_sub itself.
    # ------------------------------------------------------------------
    def compute_U0_background(self, E, u0_mode="trap_sub_only",
                              E0=0.0, mu=None, N_p=200):
        """
        Return the PRODUCTION background U_0(E) with the correct pipeline sign,
        so K(E) = compute_U0_background(E, ...) + U_correction.

        u0_mode :
          'trap_sub_only' (DEFAULT, the only production scheme) ->
                U_0 = -compute_U0_trap_sub(E, E0, mu)
                Subtracted trap pole sum ONLY; the free continuum part is
                analytic and absorbed into U_correction by calibration.  This
                is the charge-generalizable path (the charged free continuum
                has no closed form) and is what every validated result ran on.
                The leading minus is applied HERE, once and for all.
        """
        if u0_mode == "trap_sub_only":
            return -self.compute_U0_trap_sub(E, E0=E0, mu=mu)
        elif u0_mode == "free_minus_trap":
            raise NotImplementedError(
                "unsupported background scheme 'free_minus_trap'; "
                "use the default 'trap_sub_only' scheme")
        else:
            raise ValueError(
                f"u0_mode must be 'trap_sub_only', got {u0_mode!r}")
