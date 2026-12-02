"""Constrained minimization of the lower spin-adiabatic (SA-UKS) state.

At a fixed set of interatomic distances, minimize E_adia^- (the lower SA-UKS
state) with the exact-constraint trust-region/BFGS machinery of
``constrained_mecp``; E_adia^+ = E^- + Delta_soc is read at the same geometry.
One SOC force job (rem 2094 10 / 2096 2) per evaluation (see constrained_soc).
"""

import numpy as np

from chemlab.util.constrained_soc import constrained_soc
from chemlab.util.mecp import BOHR_PER_ANGSTROM, Hartree_to_kcal


class constrained_sa_min(constrained_soc):
    def calc_new_gradient(self):
        lower = self.state_1.out
        upper = self.state_2.out
        structure = self.state_1.inp.molecule.return_xyz_list().astype(float)
        g_minus = np.asarray(lower.force, dtype=float) * BOHR_PER_ANGSTROM
        self.energy_gap = float(lower.ene - upper.ene)          # -Delta_soc
        self.average_energy = 0.5 * float(lower.ene + upper.ene)
        self.gap_penalty = 0.0
        self.energy_gradient = self.project_to_constraint_tangent(g_minus, structure)
        self.gap_gradient = np.zeros_like(self.energy_gradient)
        self.optimization_gradient = self.energy_gradient
        self.objective_value = float(lower.ene)
        self.parallel_gradient = self.energy_gradient
        self.orthogonal_gradient = self.gap_gradient
        return self.optimization_gradient

    # Practical convergence for large systems: the Cartesian BFGS with projected constraints wanders on
    # soft modes with |g| ~ 1e-3 Ha/A while E- changes by < 1e-5 Ha.  Accept the point when the projected
    # gradient is below `loose_grad_tol` AND E- has decreased by less than `energy_stall_tol` over the last
    # `energy_stall_window` accepted steps (the energy error from the residual gradient is then < 0.1 kcal/mol).
    loose_grad_tol = 3.0e-3        # Ha/Angstrom (max component of the projected gradient)
    energy_stall_tol = 2.0e-5      # Ha
    energy_stall_window = 3

    def check_convergence(self):
        converged = super().check_convergence()
        self.convergence_mode = "tight" if converged else None
        if not converged and self.accepted_gradient is not None:
            e = self.accepted_energy_1_list
            gmax = float(np.max(np.abs(self.accepted_gradient)))
            if (len(e) > self.energy_stall_window and gmax < self.loose_grad_tol
                    and (e[-1 - self.energy_stall_window] - e[-1]) < self.energy_stall_tol):
                converged = True; self.convergence_mode = "energy"
                print(f"SA-min: accepted by the energy-stall criterion (|g|max {gmax:.2e} < {self.loose_grad_tol:.1e} Ha/A, "
                      f"dE- over last {self.energy_stall_window} accepted steps {e[-1 - self.energy_stall_window] - e[-1]:.2e} Ha)")
        if self.accepted_structure is not None:
            print(
                "SA-min status: "
                f"E-={self.accepted_energy_1:.10f} Ha; E+={self.accepted_energy_2:.10f} Ha; "
                f"Delta_soc={(self.accepted_energy_2 - self.accepted_energy_1) * Hartree_to_kcal:.5f} kcal/mol; "
                f"E_S={self.diabatic_energy_1:.10f}; E_T={self.diabatic_energy_2:.10f}; "
                f"V={self.soc_coupling:.6e} Ha"
            )
        return converged


    # --- BFGS initial scaling (Nocedal & Wright eq. 6.20): rescale the identity inverse Hessian by
    #     (s.y)/(y.y) at the first accepted step; this removes most of the slow start for large systems.
    def _update_inverse_hessian(self, step, gradient_change):
        s = np.asarray(step, dtype=float).ravel(); y = np.asarray(gradient_change, dtype=float).ravel()
        curv = float(np.dot(s, y))
        if not getattr(self, "_bfgs_scaled", False) and np.isfinite(curv) and curv > 1.0e-10:
            scale = curv / max(float(np.dot(y, y)), 1.0e-20)
            self._reset_inverse_hessian(len(s), scale=scale)
            self._bfgs_scaled = True
            print(f"BFGS: initial inverse-Hessian scale set to {scale:.4e} A^2/Ha")
        super()._update_inverse_hessian(step, gradient_change)
