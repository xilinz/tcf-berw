"""Trapped levels by Lagrange-mesh diagonalisation, converged in mesh size and box radius."""
import numpy as np
from .lagrange_mesh import LagrangeMesh
from .Constants import hbarc

N_MESH_CAP = 4000     # largest Lagrange mesh tried before the spectrum is declared unconverged

class TrappedStateSolver:
    """Trapped levels of an interaction (core.separable / nonlocal kernels) in the harmonic trap by Lagrange-mesh
    diagonalisation; get_direct_spectrum(...) returns levels converged to rtol in mesh size and box radius."""
    def __init__(self, interaction, a_match=15.0, N_in=60):
        self.inter = interaction
        self.a_match = a_match
        
        if self.inter.omega <= 0:
            raise ValueError("w_trap must be > 0 to solve for trapped states.")
            
        self.mesh_in = LagrangeMesh(N_mesh=N_in, a_match=a_match, M_R=self.inter.M_R)
        self._last_lambda = None

    def get_direct_spectrum(self, lambda_coup=0.0, num_states=5, r_box=None, N_box=None,
                            rtol=1e-6, E_cap=None, r_grow_b=4.0, max_r_iter=8,
                            verbose=True):
        """
        Computes the trapped spectrum via brute-force diagonalization, with
        RIGOROUS convergence in BOTH the mesh dimension N_mesh AND the box size
        r_box.

        Why both are needed
        --------------------
        A Lagrange mesh discretises the radial coordinate on [0, r_box] with
        N_mesh points. Convergence at a fixed radius controls the mesh error only.
        Increase the box radius independently to resolve the outer turning points
        of the highest requested states and suppress finite-box energy shifts.

        Convergence scheme
        ------------------
        The outer loop increases r_box by `r_grow_b` oscillator lengths per step,
        starting from the classical-turning-point estimate.  The inner loop
        converges N_mesh at each r_box (a larger box automatically needs more
        points, which the inner loop finds).  We require the selected states
        -- those with E <= E_cap, bound states included (or the bound states and the first num_states positive
        ones if E_cap is None) --
        to be stable to `rtol` across the box growth.  Because those are exactly
        the box-sensitive states, requiring their stability forces r_box large
        enough for the highest state we actually want, so every returned
        state-of-interest is certified.  No post-hoc discarding is needed.

        Parameters
        ----------
        E_cap     : if given, the convergence check tracks only states with
                    0 < E <= E_cap (the physically relevant set); margin states
                    above the cap do not drive the box size.
        r_grow_b  : box growth per outer iteration, in oscillator lengths b.
        max_r_iter: maximum number of box-doubling steps.
        """
        b_length = 1.0 / np.sqrt(self.inter.M_R * self.inter.omega)

        # 1. Auto-calculate safe starting r_box if None
        if r_box is None:
            # Unperturbed HO energy of the highest requested state, E_n ~ (2n+L+3/2) w
            E_ho_max = (2.0 * (num_states - 1) + self.inter.l + 1.5) * self.inter.omega
            r_tp = np.sqrt(2.0 * E_ho_max / (self.inter.M_R * self.inter.omega**2))
            r_box = r_tp + 6.0 * b_length

        # 2. Single-shot calculation if N_box is specified (caller takes control)
        if N_box is not None:
            large_mesh = LagrangeMesh(N_mesh=N_box, a_match=r_box, M_R=self.inter.M_R)
            H_full = self.inter.assemble_internal_hamiltonian(large_mesh, lambda_coup)
            evals, _ = np.linalg.eigh(H_full)
            return evals

        # --- helper: which eigenvalues are the 'states of interest' to certify ---
        def _tracked(ev):
            # bound states (E <= 0) are always certified, in addition to the positive states asked for
            neg, pos = ev[ev <= 0], ev[ev > 0]
            if E_cap is not None:
                sel = pos[pos <= E_cap]
                # ensure at least a few states are tracked even if cap is tiny
                sel = sel if sel.size >= 3 else pos[:max(3, min(num_states, pos.size))]
                return np.concatenate([neg, sel])
            return np.concatenate([neg, pos[:num_states]])

        # relative change, with hbar omega as the energy unit near threshold (a level at E ~ 0 has no relative
        # precision; for |E| >= omega, i.e. every level of a repulsive or weakly attractive spectrum, this is |dE/E|)
        w_unit = float(self.inter.omega)
        rel = lambda a, b: np.max(np.abs(a - b) / np.maximum(np.abs(b), w_unit))

        # --- inner loop: converge N_mesh at a FIXED r_box ------------------------
        def _converge_Nmesh(rb):
            # mesh must exceed the number of states we read (N_mesh eigenvalues
            # from an N_mesh x N_mesh H); scale start with num_states.
            # A short-range form factor (e.g. a near-contact separable calibration, R ~ 0.02 fm) in a large
            # trap needs N_mesh ~ sqrt(r_box / R) * O(10); the schedule therefore continues past the
            # default end in coarser steps, and fails loudly rather than returning an unconverged spectrum
            # (which the box loop below would otherwise certify, since two equally under-resolved boxes agree).
            start_N = max(100, int(1.3 * num_states) + 50)
            end_N = max(start_N + 500, int(3.0 * num_states) + 200)
            schedule = list(range(start_N, end_N, 50)) + list(range(end_N - 50 + 200, N_MESH_CAP + 1, 200))
            prev = None; md = np.inf
            for current_N in schedule:
                mesh = LagrangeMesh(N_mesh=current_N, a_match=rb, M_R=self.inter.M_R)
                H = self.inter.assemble_internal_hamiltonian(mesh, lambda_coup)
                ev, _ = np.linalg.eigh(H)
                tr = _tracked(ev)
                if prev is not None and tr.size == prev.size and tr.size > 0:
                    md = rel(tr, prev)
                    if md < rtol:
                        return ev, current_N, md
                prev = tr
            raise RuntimeError(f"trapped spectrum: N_mesh not converged to rtol={rtol:g} by N={N_MESH_CAP} "
                               f"(r_box={rb:.1f} fm, last rel.diff={md:.1e})")

        # --- outer loop: grow r_box until tracked states stop moving -------------
        prev_track = None
        evals = None
        for r_iter in range(int(max_r_iter)):
            evals, N_used, md_mesh = _converge_Nmesh(r_box)
            track = _tracked(evals)
            if prev_track is not None:
                m = min(track.size, prev_track.size)
                if m > 0:
                    md_box = rel(track[:m], prev_track[:m])
                    if md_box < rtol:
                        if verbose:
                            print(f"    [Converged: mesh+box] r_box={r_box:.1f} fm "
                                  f"(N_mesh={N_used}), box rel.diff={md_box:.2e}, "
                                  f"mesh rel.diff={md_mesh:.2e}, tracked={track.size}")
                        return evals
            prev_track = track
            r_box += r_grow_b * b_length      # grow the box and re-converge N_mesh

        from ..alerts import warn
        warn(f"trapped spectrum: box radius not converged after max_r_iter={max_r_iter} enlargements "
             f"(r_box={r_box:.1f} fm): the tracked levels still change by more than rtol={rtol:g}; "
             f"the levels returned may be inaccurate.")
        return evals
