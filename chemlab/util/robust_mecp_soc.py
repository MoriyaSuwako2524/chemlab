"""Trust-region optimization on spin-adiabatic surfaces."""

import os

import numpy as np

from chemlab.util.file_system import qchem_out_force, qchem_out_soc
from chemlab.util.mecp import BOHR_PER_ANGSTROM
from chemlab.util.robust_mecp import robust_mecp


class robust_mecp_soc(robust_mecp):
    """Optimize the upper spin-adiabatic branch with a trust region.

    SOC produces an avoided crossing, so E_minus == E_plus is not a valid
    equality constraint. E_plus is the smooth spin-adiabatic counterpart of
    the minimax MECP objective.
    """

    def __init__(self):
        super().__init__()
        self.different_type = "soc"
        self.diabatic_energy_1 = None
        self.diabatic_energy_2 = None
        self.soc_coupling = None
        self.objective_gradient = None

    def generate_new_inp(self):
        self.state_1.job_name = (
            f"{self.prefix}{self.state_1._spin}_job{self.job_num}.inp"
        )
        output = os.path.join(self.out_path, self.state_1.job_name)
        with open(output, "w") as handle:
            handle.write(self.state_1.inp.molecule.return_output_format())
            handle.write(self.state_1.inp.remain_texts)

    def read_output(self):
        output_name = (
            f"{self.prefix}{self.state_1._spin}_job{self.job_num}.out"
        )
        output = os.path.join(self.out_path, output_name)
        print(f"Reading spin-adiabatic output file: {output}")

        lower = qchem_out_force()
        lower.read_file(output, self_check=False, different_type="soc")
        soc = qchem_out_soc()
        soc.read_file(output)
        if soc.final_adiabatic_ene is None or soc.final_soc_ene is None:
            raise ValueError("Q-Chem output contains no spin-adiabatic energy")
        if lower.force is None or lower.force_e1 is None or lower.force_e2 is None:
            raise ValueError("Q-Chem output contains incomplete SOC gradients")

        gap = float(soc.final_soc_ene)
        if not np.isfinite(gap) or gap <= 0.0:
            raise ValueError(f"Invalid spin-adiabatic gap: {gap}")
        delta = float(soc._e1 - soc._e2)
        prefactor_1 = 0.5 * (1.0 - delta / gap)
        prefactor_2 = 0.5 * (1.0 + delta / gap)
        if min(abs(prefactor_1), abs(prefactor_2)) < 1.0e-8:
            raise ValueError(
                "Cannot reconstruct the upper gradient far from the crossing"
            )

        lower_gradient = np.asarray(lower.force, dtype=float)
        diabatic_gradient_1 = (
            np.asarray(lower.force_e1, dtype=float) / prefactor_1
        )
        diabatic_gradient_2 = (
            np.asarray(lower.force_e2, dtype=float) / prefactor_2
        )
        upper_gradient = (
            -lower_gradient + diabatic_gradient_1 + diabatic_gradient_2
        )

        lower.force = lower_gradient.T
        upper = qchem_out_force()
        upper.force = upper_gradient.T
        lower.ene = float(soc.final_adiabatic_ene)
        upper.ene = lower.ene + gap
        lower.final_adiabatic_ene = lower.ene
        lower.final_soc_ene = gap
        lower.final_vsoc_ene = soc.final_vsoc_ene
        lower._e1 = soc._e1
        lower._e2 = soc._e2
        self.state_1.out = lower
        self.state_2.out = upper
        self.state_1.ene_list.append(lower.ene)
        self.state_2.ene_list.append(upper.ene)
        self.state_1.gradient_list.append(lower.force)
        self.state_2.gradient_list.append(upper.force)
        self.diabatic_energy_1 = float(soc._e1)
        self.diabatic_energy_2 = float(soc._e2)
        self.soc_coupling = float(soc.final_vsoc_ene)

    def calc_new_gradient(self):
        energy_minus = float(self.state_1.out.ene)
        energy_plus = float(self.state_2.out.ene)
        gradient_minus = (
            np.asarray(self.state_1.out.force, dtype=float)
            * BOHR_PER_ANGSTROM
        )
        gradient_plus = (
            np.asarray(self.state_2.out.force, dtype=float)
            * BOHR_PER_ANGSTROM
        )
        self.energy_gap = energy_plus - energy_minus
        self.average_energy = 0.5 * (energy_minus + energy_plus)
        self.average_gradient = 0.5 * (gradient_minus + gradient_plus)
        self.difference_gradient = gradient_plus - gradient_minus
        self.objective_gradient = gradient_plus
        # Retain shared trust-region bookkeeping attribute names.
        self.tangent_gradient = self.objective_gradient
        self.parallel_gradient = self.objective_gradient
        self.orthogonal_gradient = np.zeros_like(self.objective_gradient)
        self.merit_value = energy_plus
        return self.objective_gradient

    def update_structure(self):
        if self.accepted_structure is None:
            raise RuntimeError("No accepted spin-adiabatic evaluation")
        if self.trust_radius is None:
            self.trust_radius = float(self.max_stepsize)
        gradient = self.accepted_tangent_gradient.ravel()
        if self.inv_hess is None:
            self._reset_inverse_hessian(len(gradient))
        step = (-self.inv_hess @ gradient).reshape(
            self.accepted_structure.shape
        )
        step -= np.mean(step, axis=0)
        if float(np.sum(self.accepted_tangent_gradient * step)) >= 0.0:
            step = -np.array(self.accepted_tangent_gradient, copy=True)
            step -= np.mean(step, axis=0)
        step_norm = float(np.linalg.norm(step))
        if step_norm > self.trust_radius:
            step *= self.trust_radius / step_norm
        self.last_proposed_step = np.array(step, copy=True)
        self._set_structure(self.accepted_structure + step)
        return step

    def check_convergence(self):
        if self.accepted_structure is None:
            return False
        gradient_max = float(
            np.max(np.linalg.norm(self.accepted_tangent_gradient, axis=1))
        )
        displacement_max = (
            np.inf
            if self.last_accepted_step is None
            else float(np.max(np.linalg.norm(self.last_accepted_step, axis=1)))
        )
        converged = (
            gradient_max < self.grad_tol
            and displacement_max < self.disp_tol
        )
        print(
            "Spin-adiabatic convergence: "
            f"E-={self.accepted_energy_1:.10f} Ha; "
            f"E+={self.accepted_energy_2:.10f} Ha; "
            f"gap={abs(self.accepted_gap):.5e} Ha; "
            f"upper-gradient max={gradient_max:.5e} Ha/Angstrom "
            f"(< {self.grad_tol:.5e}); "
            f"displacement max={displacement_max:.5e} Angstrom "
            f"(< {self.disp_tol:.5e}); "
            f"converged={converged}"
        )
        return converged
