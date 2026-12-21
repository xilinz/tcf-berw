"""SeparableInteraction: parameters of the separable calibration interaction (range R, strength, L, reduced mass,
Coulomb strength, trap frequency) as consumed by the core solvers."""
import numpy as np

class SeparableInteraction:
    """
    Module 2: Defines the local background potentials and the non-local 
    separable interaction for the TCF-BERW framework.
    """
    def __init__(self, M_R, alpha_c, omega, l_ang, R_range,
                 coulomb_form="point", R_coul=None):
        """
        Parameters:
        -----------
        M_R     : float, reduced mass
        alpha_c : float, Coulomb strength (Z1 * Z2 * e^2)
        omega   : float, harmonic trap frequency
        l_ang   : int, partial wave / orbital angular momentum (l)
        R_range : float, range parameter for the separable Gaussian
        """
        self.M_R = M_R
        self.alpha_c = alpha_c
        self.omega = omega
        self.l = l_ang
        self.R = R_range
        self.coulomb_form = str(coulomb_form).lower()
        if self.coulomb_form != "point" or R_coul is not None:
            raise ValueError("the separable calibration interaction uses point Coulomb only")
        self.R_coul = None
        # Normalization for the reduced form factor \tilde{g}_\ell(r)
        # N_l = 1 / \sqrt{2 * M_R * R^{2l + 5}} (Strictly dimensionless lambda)
        self.N_l = 1.0 / np.sqrt(2.0 * self.M_R * (self.R ** (2 * self.l + 5)))

    def reduced_form_factor_ir_wo_wts(self, r):
        """ 
        Evaluates the pure unweighted reduced form factor \\tilde{g}_\\ell(r).
        Scales exactly as r^{l+1} at the origin.
        """
        return self.N_l * (r ** (self.l + 1)) * np.exp(- (r**2) / (2.0 * self.R**2))

    def v_point_coulomb(self, r):
        """Pure point-Coulomb background used by the quantization condition."""
        return self.alpha_c / r

    def v_coulomb(self, r):
        """Coulomb potential of the calibration interaction: point Coulomb."""
        return self.v_point_coulomb(r)
    def v_trap(self, r):
        """ Harmonic oscillator trap: 1/2 M_R omega^2 r^2 """
        return 0.5 * self.M_R * (self.omega**2) * (r**2)

    def v_centrifugal(self, r):
        """ Centrifugal barrier: l(l+1) / (2 M_R r^2) """
        if self.l == 0:
            return np.zeros_like(r)
        return (self.l * (self.l + 1)) / (2.0 * self.M_R * r**2)

    def background_potential_matrix(self, r_ir_wo_wts):
        """
        Constructs the diagonal matrix of the local background potentials: 
        V_bg = V_coulomb + V_trap + V_centrifugal.
        """
        # U0 is defined relative to the pure point-Coulomb trap background.
        V_local = self.v_point_coulomb(r_ir_wo_wts) + \
                  self.v_trap(r_ir_wo_wts) + \
                  self.v_centrifugal(r_ir_wo_wts)
        return np.diag(V_local)

    def separable_potential_matrix(self, lambda_coup, r_ir_wo_wts, w_ir_wo_wts, a_match):
        """
        Matrix representation of the non-local separable potential.
        W_ij = lambda * [ \\tilde{g}_\\ell(r_i) \\sqrt{a w_i} ] * [ \\tilde{g}_\\ell(r_j) \\sqrt{a w_j} ]
        """
        # 1. Evaluate pure form factor
        g_r = self.reduced_form_factor_ir_wo_wts(r_ir_wo_wts)
        
        # 2. Absorb the quadrature weights to create the fully weighted vector (_ir convention)
        # Note: w_ir_wo_wts are the dimensionless weights on [0, 1]. The physical measure is a * w_i.
        v_ir = g_r * np.sqrt(w_ir_wo_wts * a_match)
        
        # 3. The non-local matrix is the outer product of the weighted vectors
        return lambda_coup * np.outer(v_ir, v_ir)
        
    def assemble_internal_hamiltonian(self, mesh, lambda_coup):
        """
        Assembles the full Hermitian internal Hamiltonian:
        H_int = (T + L) + V_bg + V_sep.
        
        Parameters:
        -----------
        mesh : Instance of LagrangeMesh (from Module 1)
        """
        r = mesh.r_ir_wo_wts
        H_bg = np.diag(self.v_coulomb(r) + self.v_trap(r)
                       + self.v_centrifugal(r))
        V_sep = self.separable_potential_matrix(lambda_coup, 
                                                mesh.r_ir_wo_wts, 
                                                mesh.w_ir_wo_wts, 
                                                mesh.a)
        
        # mesh.T_kin_ir_jc already contains the Bloch operator from Module 1
        H_int = mesh.T_kin_ir_jc + H_bg + V_sep
        return H_int
