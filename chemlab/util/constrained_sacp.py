"""Constrained spin-adiabatic crossing-point (SACP) search.

Implements the search of Appendix D of the SA-UKS gradient manuscript under
exact distance constraints: at a fixed reaction coordinate, locate the
geometry with the smallest spin-adiabatic gap Delta_soc = E+ - E- while
lowering E- along the seam.  Harvey's two-step construction is used:

* seam-restoring ("normal") step along the diabatic difference gradient
  d = grad(E_S) - grad(E_T):  -(E_S - E_T) d / |d|^2.  Because
  Delta_soc^2 = (E_S - E_T)^2 + 4 V^2 with V slowly varying, the minimum of
  Delta_soc along d is the diabatic seam E_S = E_T (the manuscript's f-vector
  Delta_soc * (grad E+ - grad E-) becomes 2 grad V at the seam, which cannot be
  used as a Newton direction for a gap that cannot vanish).
* BFGS/trust-region "tangent" step on grad(E-) projected orthogonal to d and
  to the constraint gradients (the manuscript's g-vector).

Acceptance uses the exact-penalty merit  E- + mu |E_S - E_T|  (as in
robust_mecp).  One SOC force job (rem 2094 10 / 2096 2) per evaluation
supplies E-, Delta_soc, E_S, E_T, V and the three gradient blocks.
"""

import numpy as np

from chemlab.util.constrained_soc import constrained_soc
from chemlab.util.mecp import BOHR_PER_ANGSTROM, Hartree_to_kcal


class constrained_sacp(constrained_soc):
    def __init__(self):
        super().__init__()
        self.merit_penalty = 10.0          # exact penalty on |E_S - E_T| (dimensionless)
        self.normal_fraction = 0.8         # max share of the trust radius for the seam step
        self.stall_window = 4              # accepted steps with merit change < stall_tol -> stalled
        self.stall_tol = 1.0e-7            # Hartree
        self.gap_tol = None                # convergence tolerance on |E_S - E_T| (default energy_tol)
        self.stalled = False
        self.sa_gap = None                 # E+ - E-
        self.tangent_gradient = None
        self.difference_gradient = None
        self.accepted_difference_gradient = None
        self.accepted_gap = None
        self.accepted_sa_gap = None
        self.accepted_merit_list = []
        self.loose_grad_tol = 3.0e-3       # Ha/A, energy-stall acceptance
        self.energy_stall_tol = 2.0e-5     # Ha
        self.energy_stall_window = 3
        self.convergence_mode = None

    # --- objective ------------------------------------------------------------
    def calc_new_gradient(self):
        lower = self.state_1.out
        upper = self.state_2.out
        structure = self.state_1.inp.molecule.return_xyz_list().astype(float)
        g_minus = np.asarray(lower.force, dtype=float) * BOHR_PER_ANGSTROM
        g_plus = np.asarray(upper.force, dtype=float) * BOHR_PER_ANGSTROM
        g_s = np.asarray(self.diabatic_gradient_1, dtype=float) * BOHR_PER_ANGSTROM
        g_t = np.asarray(self.diabatic_gradient_2, dtype=float) * BOHR_PER_ANGSTROM

        self.energy_gap = float(self.diabatic_energy_1 - self.diabatic_energy_2)  # E_S - E_T
        self.sa_gap = float(upper.ene - lower.ene)
        self.average_energy = 0.5 * float(lower.ene + upper.ene)

        d = self.project_to_constraint_tangent(g_s - g_t, structure)
        dd = float(np.sum(d * d))
        if dd < 1.0e-20:
            raise ValueError("Diabatic gradients are indistinguishable within the constraint tangent")
        gm = self.project_to_constraint_tangent(g_minus, structure)
        self.difference_gradient = d
        self.tangent_gradient = gm - d * (float(np.sum(gm * d)) / dd)
        # Appendix-D f-vector kept for diagnostics
        x1 = self.project_to_constraint_tangent(g_plus - g_minus, structure)
        self.appendix_f = self.sa_gap * x1
        self.merit_value = float(lower.ene) + self.merit_penalty * abs(self.energy_gap)

        # names used by constrained_mecp.process_current_evaluation
        self.optimization_gradient = self.tangent_gradient
        self.objective_value = self.merit_value
        self.energy_gradient = gm
        self.gap_gradient = d
        self.parallel_gradient = self.tangent_gradient
        self.orthogonal_gradient = d
        return self.tangent_gradient

    def process_current_evaluation(self):
        accepted = super().process_current_evaluation()
        if accepted:
            self.accepted_difference_gradient = np.array(self.difference_gradient, copy=True)
            self.accepted_merit_list.append(float(self.objective_value))
            self.accepted_gap = float(self.energy_gap)
            self.accepted_sa_gap = float(self.sa_gap)
        return accepted

    # --- step -------------------------------------------------------------------
    def update_structure(self):
        if self.accepted_structure is None or self.accepted_gradient is None:
            raise RuntimeError("No accepted SACP evaluation is available")
        if self.trust_radius is None:
            self.trust_radius = float(self.max_stepsize)

        d = self.accepted_difference_gradient
        dd = float(np.sum(d * d))
        normal_step = -self.accepted_gap * d / dd
        normal_norm = float(np.linalg.norm(normal_step))
        normal_limit = self.normal_fraction * self.trust_radius
        if normal_norm > normal_limit:
            normal_step *= normal_limit / normal_norm
            normal_norm = normal_limit

        gradient = self.accepted_gradient.ravel()
        if self.inv_hess is None:
            self._reset_inverse_hessian(len(gradient))
        tangent_step = (-self.inv_hess @ gradient).reshape(self.accepted_structure.shape)
        tangent_step = self._project_seam_tangent(tangent_step, d)
        if float(np.sum(self.accepted_gradient * tangent_step)) >= 0.0:
            tangent_step = self._project_seam_tangent(-self.accepted_gradient, d)
        tangent_norm = float(np.linalg.norm(tangent_step))
        tangent_limit = np.sqrt(max(self.trust_radius ** 2 - normal_norm ** 2, 0.0))
        if tangent_norm > tangent_limit and tangent_norm > 0.0:
            tangent_step *= tangent_limit / tangent_norm

        step = normal_step + tangent_step
        step_norm = float(np.linalg.norm(step))
        if step_norm > self.trust_radius:
            step *= self.trust_radius / step_norm
        candidate = self.enforce_distance_constraint(self.accepted_structure + step)
        self.last_proposed_step = candidate - self.accepted_structure
        self._set_structure(candidate)
        return self.last_proposed_step

    def _project_seam_tangent(self, vector, d):
        v = self.project_to_constraint_tangent(vector, self.accepted_structure)
        dd = float(np.sum(d * d))
        v = v - d * (float(np.sum(v * d)) / dd)
        return self.project_to_constraint_tangent(v, self.accepted_structure)

    # --- convergence ------------------------------------------------------------
    def check_convergence(self):
        if self.accepted_structure is None or self.accepted_gradient is None:
            return False
        _, distances = self._constraint_gradients(self.accepted_structure)
        targets = np.asarray([c[2] for c in self.distance_constraints])
        constraint_error = float(np.max(np.abs(distances - targets)))
        gradient_max = float(np.max(np.abs(self.accepted_gradient)))
        displacement_max = (np.inf if self.last_accepted_step is None
                            else float(np.max(np.linalg.norm(self.last_accepted_step, axis=1))))
        gap_tol = self.gap_tol if self.gap_tol is not None else self.energy_tol
        tol_c = self.constraint_tolerance if self.constraint_tolerance is not None else self.disp_tol
        gap = abs(self.accepted_gap)
        converged = (gap < gap_tol and gradient_max < self.grad_tol
                     and displacement_max < self.disp_tol and constraint_error < tol_c)
        # energy-stall acceptance (large systems): on the seam, with a small residual tangent gradient and
        # E- no longer decreasing, the point is converged for PES purposes (error < 0.1 kcal/mol)
        self.convergence_mode = "tight" if converged else None
        e1 = self.accepted_energy_1_list
        if (not converged and gap < gap_tol and constraint_error < tol_c and gradient_max < self.loose_grad_tol
                and len(e1) > self.energy_stall_window
                and (e1[-1 - self.energy_stall_window] - e1[-1]) < self.energy_stall_tol):
            converged = True; self.convergence_mode = "energy"
            print(f"SACP: accepted by the energy-stall criterion (|g|max {gradient_max:.2e} < {self.loose_grad_tol:.1e} Ha/A, "
                  f"dE- over last {self.energy_stall_window} accepted steps {e1[-1 - self.energy_stall_window] - e1[-1]:.2e} Ha)")
        # stall detection: the merit has stopped improving (seam unreachable at this coordinate)
        self.stalled = False
        m = self.accepted_merit_list
        if (not converged and len(m) > self.stall_window
                and (m[-1 - self.stall_window] - m[-1]) < self.stall_tol
                and self.trust_radius <= 4.0 * self.min_trust_radius):
            self.stalled = True
        print(
            "SACP convergence: "
            f"E-={self.accepted_energy_1:.10f} Ha; E+={self.accepted_energy_2:.10f} Ha; "
            f"Delta_soc={self.accepted_sa_gap * Hartree_to_kcal:.5f} kcal/mol; "
            f"|E_S-E_T|={gap:.5e} Ha (< {gap_tol:.5e}); "
            f"seam-tangent gradient max={gradient_max:.5e} Ha/Angstrom (< {self.grad_tol:.5e}); "
            f"displacement max={displacement_max:.5e} Angstrom (< {self.disp_tol:.5e}); "
            f"constraint error={constraint_error:.5e} Angstrom; "
            f"merit={m[-1]:.10f} Ha; trust radius={self.trust_radius:.5e} Angstrom; "
            f"converged={converged}; stalled={self.stalled}"
        )
        if self.stalled:
            print("SACP search stalled: the diabatic seam is not reachable at this coordinate; "
                  "stopping at the best merit point")
        return converged or self.stalled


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
