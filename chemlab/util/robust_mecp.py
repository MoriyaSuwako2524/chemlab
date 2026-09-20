"""Trust-region minimum-energy crossing-point optimizer."""

import numpy as np

from chemlab.util.mecp import BOHR_PER_ANGSTROM, mecp


class robust_mecp(mecp):
    """Optimize an MECP with explicit seam-normal and seam-tangent steps.

    The equality constraint is ``E1 - E2 = 0``.  Its gradient supplies a
    first-order normal correction, while the average-energy gradient projected
    into the seam tangent lowers the crossing energy.  An exact-penalty merit
    function and a trust radius reject the high-energy drift that occurred in
    the legacy unconditional BFGS optimizer.
    """

    def __init__(self):
        super().__init__()
        self.merit_penalty = 10.0
        self.trust_radius = None
        self.min_trust_radius = 1.0e-5
        self.objective_acceptance_tolerance = 1.0e-8
        self.max_inverse_hessian_condition = 1.0e8

        self.energy_gap = None
        self.average_energy = None
        self.average_gradient = None
        self.difference_gradient = None
        self.tangent_gradient = None
        self.merit_value = None

        self.accepted_structure = None
        self.accepted_tangent_gradient = None
        self.accepted_difference_gradient = None
        self.accepted_gap = None
        self.accepted_merit = None
        self.accepted_energy_1 = None
        self.accepted_energy_2 = None
        self.accepted_energy_1_list = []
        self.accepted_energy_2_list = []
        self.last_accepted_step = None
        self.last_proposed_step = None
        self.last_trial_accepted = None
        self.rejected_steps = 0

    def _set_structure(self, structure):
        self.state_1.inp.molecule.replace_new_xyz(structure)
        self.state_2.inp.molecule.replace_new_xyz(structure)

    def restore_accepted_structure(self):
        if self.accepted_structure is None:
            raise RuntimeError("No accepted MECP structure is available")
        self._set_structure(self.accepted_structure)

    @staticmethod
    def _project_tangent(vector, difference_gradient):
        denominator = float(np.sum(difference_gradient * difference_gradient))
        if denominator < 1.0e-20:
            raise ValueError("The two state gradients are indistinguishable")
        component = float(np.sum(vector * difference_gradient)) / denominator
        return vector - component * difference_gradient

    def calc_new_gradient(self):
        energy_1 = self.state_1.out.ene
        energy_2 = self.state_2.out.ene
        if energy_1 is None or energy_2 is None:
            raise ValueError("Both state energies are required for MECP optimization")
        if self.state_1.out.force is None or self.state_2.out.force is None:
            raise ValueError("Both state gradients are required for MECP optimization")

        gradient_1 = (
            np.asarray(self.state_1.out.force, dtype=float) * BOHR_PER_ANGSTROM
        )
        gradient_2 = (
            np.asarray(self.state_2.out.force, dtype=float) * BOHR_PER_ANGSTROM
        )
        if gradient_1.shape != gradient_2.shape:
            raise ValueError("State gradients have different shapes")

        self.energy_gap = float(energy_1 - energy_2)
        self.average_energy = 0.5 * float(energy_1 + energy_2)
        self.average_gradient = 0.5 * (gradient_1 + gradient_2)
        self.difference_gradient = gradient_1 - gradient_2
        self.tangent_gradient = self._project_tangent(
            self.average_gradient, self.difference_gradient
        )
        self.merit_value = (
            self.average_energy + self.merit_penalty * abs(self.energy_gap)
        )

        # Preserve attributes used by existing plotting helpers.
        self.parallel_gradient = self.tangent_gradient
        self.orthogonal_gradient = (
            self.merit_penalty
            * np.sign(self.energy_gap)
            * self.difference_gradient
        )
        return self.tangent_gradient

    def _reset_inverse_hessian(self, size, scale=1.0):
        self.inv_hess = np.eye(size) * scale

    def _update_inverse_hessian(self, step, gradient_change):
        step = np.asarray(step, dtype=float).ravel()
        gradient_change = np.asarray(gradient_change, dtype=float).ravel()
        curvature = float(np.dot(step, gradient_change))
        if not np.isfinite(curvature) or curvature <= 1.0e-10:
            self._reset_inverse_hessian(len(step))
            return

        identity = np.eye(len(step))
        left = identity - np.outer(step, gradient_change) / curvature
        right = identity - np.outer(gradient_change, step) / curvature
        self.inv_hess = (
            left @ self.inv_hess @ right
            + np.outer(step, step) / curvature
        )
        condition = np.linalg.cond(self.inv_hess)
        if not np.isfinite(condition) or condition > self.max_inverse_hessian_condition:
            self._reset_inverse_hessian(len(step))

    def process_current_evaluation(self):
        """Accept or reject the current trial using the merit function."""
        if self.tangent_gradient is None or self.merit_value is None:
            raise RuntimeError("calc_new_gradient() must run before trial evaluation")

        structure = self.state_1.inp.molecule.return_xyz_list().astype(float)
        tangent_gradient = np.array(self.tangent_gradient, copy=True)
        if self.trust_radius is None:
            self.trust_radius = float(self.max_stepsize)

        if self.accepted_structure is None:
            self._reset_inverse_hessian(tangent_gradient.size)
            accepted_step = None
        else:
            if self.merit_value > (
                self.accepted_merit + self.objective_acceptance_tolerance
            ):
                self.rejected_steps += 1
                self.last_trial_accepted = False
                self.trust_radius = max(
                    self.min_trust_radius, 0.5 * self.trust_radius
                )
                print(
                    "Rejected MECP trial: "
                    f"merit={self.merit_value:.10f} Ha > "
                    f"accepted={self.accepted_merit:.10f} Ha; "
                    f"new trust radius={self.trust_radius:.5e} Angstrom"
                )
                self.restore_accepted_structure()
                return False

            accepted_step = structure - self.accepted_structure
            gradient_change = tangent_gradient - self.accepted_tangent_gradient
            self._update_inverse_hessian(accepted_step, gradient_change)
            step_norm = float(np.linalg.norm(accepted_step))
            if step_norm >= 0.8 * self.trust_radius:
                self.trust_radius = min(
                    float(self.max_stepsize), 1.25 * self.trust_radius
                )

        self.accepted_structure = np.array(structure, copy=True)
        self.accepted_tangent_gradient = tangent_gradient
        self.accepted_difference_gradient = np.array(
            self.difference_gradient, copy=True
        )
        self.accepted_gap = float(self.energy_gap)
        self.accepted_merit = float(self.merit_value)
        self.accepted_energy_1 = float(self.state_1.out.ene)
        self.accepted_energy_2 = float(self.state_2.out.ene)
        self.accepted_energy_1_list.append(self.accepted_energy_1)
        self.accepted_energy_2_list.append(self.accepted_energy_2)
        self.last_accepted_step = accepted_step
        self.last_trial_accepted = True
        return True

    def update_structure(self):
        """Propose a seam-restoring normal step plus tangent descent."""
        if self.accepted_structure is None:
            raise RuntimeError("No accepted MECP evaluation is available")
        if self.trust_radius is None:
            self.trust_radius = float(self.max_stepsize)

        difference = self.accepted_difference_gradient
        denominator = float(np.sum(difference * difference))
        if denominator < 1.0e-20:
            raise ValueError("Cannot construct an MECP normal step")

        normal_step = -self.accepted_gap * difference / denominator
        normal_norm = float(np.linalg.norm(normal_step))
        normal_limit = 0.8 * self.trust_radius
        if normal_norm > normal_limit:
            normal_step *= normal_limit / normal_norm
            normal_norm = normal_limit

        tangent_gradient = self.accepted_tangent_gradient.ravel()
        if self.inv_hess is None:
            self._reset_inverse_hessian(len(tangent_gradient))
        tangent_step = (-self.inv_hess @ tangent_gradient).reshape(
            self.accepted_structure.shape
        )
        tangent_step = self._project_tangent(tangent_step, difference)
        if np.sum(self.accepted_tangent_gradient * tangent_step) >= 0.0:
            tangent_step = self._project_tangent(
                -self.accepted_tangent_gradient, difference
            )

        tangent_step -= np.mean(tangent_step, axis=0)
        tangent_step = self._project_tangent(tangent_step, difference)
        tangent_norm = float(np.linalg.norm(tangent_step))
        tangent_limit = np.sqrt(
            max(self.trust_radius ** 2 - normal_norm ** 2, 0.0)
        )
        if tangent_norm > tangent_limit and tangent_norm > 0.0:
            tangent_step *= tangent_limit / tangent_norm

        step = normal_step + tangent_step
        step -= np.mean(step, axis=0)
        step_norm = float(np.linalg.norm(step))
        if step_norm > self.trust_radius:
            step *= self.trust_radius / step_norm

        candidate = self.accepted_structure + step
        self.last_proposed_step = np.array(step, copy=True)
        self._set_structure(candidate)
        return step

    def check_convergence(self):
        if self.accepted_structure is None or self.accepted_tangent_gradient is None:
            return False

        gap = abs(self.accepted_energy_1 - self.accepted_energy_2)
        gradient_norm = float(np.linalg.norm(self.accepted_tangent_gradient))
        if self.last_accepted_step is None:
            displacement = np.inf
        else:
            displacement = float(np.linalg.norm(self.last_accepted_step))

        converged = (
            gap < self.energy_tol
            and gradient_norm < self.grad_tol
            and displacement < self.disp_tol
        )
        print(
            "Robust-MECP convergence: "
            f"average energy={0.5 * (self.accepted_energy_1 + self.accepted_energy_2):.10f} Ha; "
            f"gap={gap:.5e} Ha (< {self.energy_tol:.5e}); "
            f"tangent gradient norm={gradient_norm:.5e} Ha/Angstrom "
            f"(< {self.grad_tol:.5e}); "
            f"displacement={displacement:.5e} Angstrom "
            f"(< {self.disp_tol:.5e}); "
            f"merit={self.accepted_merit:.10f} Ha; "
            f"trust radius={self.trust_radius:.5e} Angstrom; "
            f"converged={converged}"
        )
        return converged
