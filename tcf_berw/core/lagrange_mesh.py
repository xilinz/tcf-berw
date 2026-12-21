"""Lagrange-Legendre mesh on [0, a] regularised at r = 0 (Baye, Phys. Rep. 565 (2015) 1): nodes, weights, kinetic
energy + Bloch operator.  Used for trapped levels (core.trapped) and background poles (core.poles)."""
import numpy as np
import scipy.special as ss


class LagrangeMesh:
    """
    Module 1: Generates the spatial grid, kinetic energy + Bloch operator, 
    and boundary amplitudes using scaled shifted Legendre polynomials 
    regularized ONLY at r=0. (Ref: Baye 2015, Phys. Rept. 565).
    """
    def __init__(self, N_mesh, a_match, M_R):
        """
        Parameters:
        -----------
        N_mesh  : int, number of mesh points (N)
        a_match : float, matching channel radius (a)
        M_R     : float, reduced mass of the system
        """
        self.N = N_mesh
        self.a = a_match
        self.M_R = M_R
        
        # 1. Generate standard Legendre Gauss points and weights on [-1, 1]
        #z_i, v_i = np.polynomial.legendre.leggauss(self.N)
        z_i, v_i = ss.roots_legendre(self.N)     # for the robustness of the calulations.
        # 2. Map to dimensionless domain x in [0, 1]
        self.x_ir_wo_wts = (z_i + 1.0) / 2.0
        self.w_ir_wo_wts = v_i / 2.0  
        
        # 3. Scale to physical coordinate space r in [0, a]
        self.r_ir_wo_wts = self.a * self.x_ir_wo_wts
        
        # 4. Dimensionless Symmetrized Kinetic + Bloch Operator on [0, 1]
        # This exactly implements Baye's Eqs. (3.128) and (3.129)
        self.T_plus_L_hat = self._T_plus_Bloch_matrix(self.x_ir_wo_wts)
        
        # 5. Scale to physical Kinetic Energy Matrix
        # T_phys = (1 / 2 M_R a^2) * \hat{T_plus_L} (assuming natural units hbar=1)
        self.T_kin_ir_jc = (1.0 / (2.0 * self.M_R * self.a**2)) * self.T_plus_L_hat
        
        # 6. Evaluate the Basis Functions at the Boundary r=a (x=1)
        # Using Baye Eq. (3.122) evaluated at x=1: \hat{f}_j(1) = (-1)^{N-j} / \sqrt{x_j(1-x_j)}
        # We also divide by \sqrt{a} to account for the physical domain scaling [0, a].
        signs = (-1.0)**(self.N - np.arange(1, self.N + 1))
        self.f_bound_ir = signs / np.sqrt(self.a * self.x_ir_wo_wts * (1.0 - self.x_ir_wo_wts))
        
    def _T_plus_Bloch_matrix(self, x):
        """
        Computes the EXACT symmetric dimensionless matrix for (T + L) on [0, 1] 
        using shifted Legendre basis regularized ONLY at x=0.
        (Ref: Baye 2015, Eqs. 3.128 and 3.129)
        """
        N = len(x)
        mat = np.zeros((N, N))
        
        for i in range(N):
            xi = x[i]
            for j in range(N):
                xj = x[j]
                
                if i == j:
                    # Baye Eq. (3.129)
                    num = (4*N**2 + 4*N + 3) * xi * (1.0 - xi) - 6.0*xi + 1.0
                    den = 3.0 * xi**2 * (1.0 - xi)**2
                    mat[i, j] = num / den
                else:
                    # Baye Eq. (3.128)
                    sign = (-1.0)**(i - j)
                    prefactor = 1.0 / np.sqrt(xi * xj * (1.0 - xi) * (1.0 - xj))
                    
                    term1 = N**2 + N + 1.0
                    term2 = (xi + xj - 2.0*xi*xj) / (xi - xj)**2
                    term3 = - 1.0 / (1.0 - xi)
                    term4 = - 1.0 / (1.0 - xj)
                    
                    mat[i, j] = sign * prefactor * (term1 + term2 + term3 + term4)
                    
        return mat