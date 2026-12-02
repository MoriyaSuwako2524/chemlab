import os
from chemlab.util.file_system import qchem_file, qchem_out_force, molecule, SPIN_REF, Hartree_to_kcal
import numpy as np

BOHR_PER_ANGSTROM = 1.8897261254578281

class mecp(object):
    def __init__(self): #usually spin_1 < spin_2
        self.energy_gap_list = []
        self.iteration_list = []
        self.state_1 = mol_state()
        self.state_2 = mol_state()
        self.state_1.ene_list = []
        self.state_2.ene_list = []
        self.state_1.gradient_list = []
        self.state_2.gradient_list = []
        self.state_1.inp = qchem_file()
        self.state_2.inp = qchem_file()
        self.state_1.spin = 1
        self.state_2.spin = 3
        self.ref_path = ""
        self.ref_filename = ""
        self.prefix=""
        self.different_type="analytical"
        self.job_num = 0
        self.job_max = 100
        self.max_stepsize = 1
        self.out_path=""
        self.converge_limit = 1e-4
        self.inv_hess = None
        self.last_structure = None
        self.last_gradient = None
        self.restrain = False
        self.restrain_list = []
        self.hessian_coefficient = 0.01
        self.step_size = 0.01
        self.F_EI = 0
        self.nstep = 0           # 当前步数
        self.ffile = 0           # 是否从ProgFile恢复 (0=否)


    @property
    def energy_tol(self):
        return self.converge_limit
    @property
    def grad_tol(self):
        return self.converge_limit * 10
    @property
    def disp_tol(self):
        return self.converge_limit * 30

        
    def add_restrain(self,atom_i, atom_j, R0, K=1000.0):
        self.restrain_list.append([atom_i,atom_j,R0,K])
        self.restrain = True
        
    def read_init_structure(self):
        path = self.ref_path
        filename = self.ref_filename
        self.state_1.inp.molecule.check = True
        self.state_2.inp.molecule.check = True
        self.state_1.inp.read_file(f"{path}/{filename}")
        self.state_2.inp.read_file(f"{path}/{filename}")
        if self.prefix == "":
            self.prefix = filename[:-4]
        self.state_1.inp.molecule.multistate =   self.state_1.spin 
        self.state_2.inp.molecule.multistate =   self.state_2.spin 
        self.structure_list = [self.state_1.inp.molecule.return_xyz_list()]
        
    def read_output(self):
        if self.out_path == "":
            path = self.ref_path
        else:
            path = self.out_path
        self.state_1.out = qchem_out_force()
        self.state_2.out = qchem_out_force()
        self.state_1.job_name = "{}{}_job{}.out".format(self.prefix,self.state_1._spin,self.job_num)
        self.state_2.job_name = "{}{}_job{}.out".format(self.prefix,self.state_2._spin,self.job_num)
        print(f"Reading Qchem outpur file:{os.path.join(path,self.state_1.job_name)},{os.path.join(path,self.state_2.job_name)}, gradient_type={self.different_type}")
        self.state_1.out.read_file(os.path.join(path, self.state_1.job_name),self_check=False,different_type=self.different_type)
        self.state_2.out.read_file(os.path.join(path, self.state_2.job_name),self_check=False,different_type=self.different_type)
        self.job_num +=1
        print(f"state1 ene: {self.state_1.out.ene},state2 ene: {self.state_2.out.ene}")
        self.state_1.ene_list.append(self.state_1.out.ene)
        self.state_2.ene_list.append(self.state_2.out.ene)
        self.state_1.gradient_list.append(self.state_1.out.force)
        self.state_2.gradient_list.append(self.state_2.out.force)

    def calc_new_gradient(self):
        E1 = self.state_1.out.ene
        E2 = self.state_2.out.ene
        gradient_1 = self.state_1.out.force
        gradient_2 = self.state_2.out.force
        delta_gradient = gradient_1 - gradient_2
        norm_dg = np.linalg.norm(delta_gradient)
        if norm_dg < 1e-8:
            print("⚠️ Warning: gradient difference norm is near zero!")
            unit_delta_gradient = delta_gradient
        else:
            unit_delta_gradient = delta_gradient / norm_dg



        # Orthogonal gradient component (perpendicular to crossing surface)
        self.orthogonal_gradient = 42*(E1 - E2) * delta_gradient #don't ask me why there's a 42. It's the secret of the universe.
        print(f"orthogonal_gradient:{self.orthogonal_gradient}")
        # Project gradient_1 onto unit direction
        projection_scalar = np.sum(gradient_1 * unit_delta_gradient)
        projection_vector = projection_scalar * unit_delta_gradient

        # Parallel gradient component (tangent to crossing surface)
        self.parallel_gradient = gradient_1 - projection_vector
        print(f"parallel_gradient:{self.parallel_gradient}")
    def update_structure(self):
        #Update molecular structure using BFGS quasi-Newton step.
        # Get current structure and flatten
        structure = self.state_1.inp.molecule.return_xyz_list().astype(float)
        natom = self.state_1.inp.molecule.natom
        x_k = structure.flatten()
        g_k = (self.parallel_gradient+self.orthogonal_gradient).flatten()
        print(f"structure.shape:{structure.shape}, norm:{np.linalg.norm(structure)}")
        print(f"self.parallel_gradient.shape:{self.parallel_gradient.shape}, norm:{np.linalg.norm(self.parallel_gradient)}")
        # Apply BFGS update if past first iteration
        if self.last_structure is not None:
            dx = x_k - self.last_structure
            dg = g_k - self.last_gradient
            dxdg = np.dot(dx, dg)

            if dxdg > 1e-10:
                dx = dx[:, np.newaxis]
                dg = dg[:, np.newaxis]
                I = np.eye(len(dx))
                term1 = I - dx @ dg.T / dxdg
                term2 = I - dg @ dx.T / dxdg
                term3 = dx @ dx.T / dxdg
                self.inv_hess = term1 @ self.inv_hess @ term2 + term3
            else:
                self.inv_hess = np.eye(len(g_k))
                print(" BFGS update skipped: small dot product")
        else:
            self.inv_hess = np.eye(len(g_k))
            print("⚠️  BFGS update skipped: first step")
        # Calculate Newton step
        step_vector = -self.inv_hess @ g_k
        step_vector = step_vector.reshape((natom, 3))
        step_norm = np.linalg.norm(step_vector)
        max_step = self.max_stepsize

        if step_norm > max_step:
            print(f"🔻 Step clipped from {step_norm:.4f} Å to {max_step:.4f} Å")
            step_vector *= max_step / step_norm
        # Update structure
        new_structure = structure + step_vector
        self.state_1.inp.molecule.replace_new_xyz(new_structure)
        self.state_2.inp.molecule.carti = self.state_1.inp.molecule.carti

        # Save history for next BFGS update
        self.last_structure = x_k
        self.last_gradient = g_k

    def generate_new_inp(self):
        path = self.out_path
        self.state_1.job_name = "{}{}_job{}.inp".format(self.prefix, self.state_1._spin, self.job_num)
        self.state_2.job_name = "{}{}_job{}.inp".format(self.prefix, self.state_2._spin, self.job_num)
        with open(os.path.join(path, self.state_1.job_name), "w") as out:
            out.write(self.state_1.inp.molecule.return_output_format() + self.state_1.inp.remain_texts)
        with open(os.path.join(path, self.state_2.job_name), "w") as out:
            out.write(self.state_2.inp.molecule.return_output_format() + self.state_2.inp.remain_texts)

    def check_convergence(self):

        E1 = self.state_1.out.ene
        E2 = self.state_2.out.ene
        delta_E = abs(E1 - E2)
        # Norm of orthogonal gradient
        grad_norm = np.linalg.norm(self.orthogonal_gradient + self.parallel_gradient)
        natom = self.state_1.inp.molecule.natom
        # Structure shift
        current_structure = self.state_1.inp.molecule.return_xyz_list().astype(float).flatten()
        if self.last_structure is not None:
            last_structure = self.last_structure
            displacement = np.linalg.norm(current_structure - last_structure)
        else:
            displacement = np.inf

            #  Converge check
        converged_flags = [delta_E < self.energy_tol, grad_norm < self.grad_tol, displacement < self.disp_tol, ]
        is_converged = sum(converged_flags) >= 2
        print(
            f"Energy gap: {delta_E:.5e}, Converged? {delta_E < self.energy_tol}; \n Gradient norm: {grad_norm:.5e}, Converged? {grad_norm < self.grad_tol};\n Displacement: {displacement:.5e}, Converged? {displacement < self.disp_tol}. \n")
        return is_converged

    def restrain_ene(self, atom_i, atom_j, R0, K=1000.0):
        R_vec = self.state_1.inp.molecule.calc_array_from_atom_1_to_atom_2(atom_i, atom_j)
        Rij = np.linalg.norm(R_vec)
        delta = Rij - R0
        ene = K * delta**2
        self.EI = ene
        return ene
    def restrain_force(self, atom_i, atom_j, R0, K=1000.0):
        R_vec = self.state_1.inp.molecule.calc_array_from_atom_1_to_atom_2(atom_i, atom_j)
        Rij = np.linalg.norm(R_vec)
        delta = Rij - R0
        grad = np.zeros(( self.state_1.inp.molecule.natom,3))
        
        if Rij > 1e-8:  # avoid divide-by-zero
            dR_dqi = R_vec / Rij
            grad[atom_i, :] += dR_dqi
            grad[atom_j, :] -= dR_dqi
    
        F_restrain = 2 * K * delta * grad
        self.F_EI = F_restrain
        return F_restrain

    
    def plot_energy_progress(self):
        from IPython.display import display, clear_output
        import matplotlib.pyplot as plt
        import numpy as np

        self.iteration_list.append(self.job_num)
    
        # 获取能量信息
        e1 = np.array(self.state_1.ene_list)
        e2 = np.array(self.state_2.ene_list)
        gap = np.abs(e1 - e2)
        self.energy_gap_list = gap
    
        # 初始化轨迹记录
        if not hasattr(self, 'grad_norm_list'):
            self.grad_norm_list = []
        if not hasattr(self, 'displacement_list'):
            self.displacement_list = []
    
        # 计算梯度范数
        g_k = (self.parallel_gradient + self.orthogonal_gradient).flatten()
        grad_norm = np.linalg.norm(g_k)
        self.grad_norm_list.append(grad_norm)
    
        # 计算结构位移
        natom = self.state_1.inp.molecule.natom
        current_structure = self.state_1.inp.molecule.return_xyz_list().astype(float)
        if self.last_structure is not None:
            displacement = np.linalg.norm(current_structure - last_structure)
        else:
            displacement = np.nan
        self.displacement_list.append(displacement)
    
        # 图1：能量差
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(self.iteration_list, self.energy_gap_list, label='|Energy Gap|', color='red', linestyle='--', marker='x')
        ax1.set_xlabel('Optimization Step')
        ax1.set_ylabel('Energy Gap (Hartree)')
        ax1.set_title('Energy Gap vs. Optimization Step')
        ax1.grid(True)
        ax1.legend()
        fig1.tight_layout()
        display(fig1)
        plt.close(fig1)
    
        # 图2：两个态的能量
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.plot(self.iteration_list, e1, label='State 1 Energy', marker='o')
        ax2.plot(self.iteration_list, e2, label='State 2 Energy', marker='o')
        ax2.set_xlabel('Optimization Step')
        ax2.set_ylabel('Energy (Hartree)')
        ax2.set_title('State Energies vs. Optimization Step')
        ax2.grid(True)
        ax2.legend()
        fig2.tight_layout()
        display(fig2)
        plt.close(fig2)
    
        # 图3：梯度范数和位移
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        ax3.plot(self.iteration_list, self.grad_norm_list, label='Gradient Norm', linestyle=':', color='green')
        ax3.plot(self.iteration_list, self.displacement_list, label='Displacement (Å)', linestyle='-.', color='purple')
        ax3.set_xlabel('Optimization Step')
        ax3.set_ylabel('Gradient Norm / Displacement')
        ax3.set_title('Gradient Norm and Displacement')
        ax3.grid(True)
        ax3.legend()
        fig3.tight_layout()
        display(fig3)
        plt.close(fig3)


class constrained_upper_envelope(mecp):
    """Optimize a low-energy, small-gap point at a fixed bond distance.

    Q-Chem gradients are read in Hartree/Bohr, while molecular coordinates in
    this package are stored in Angstrom. This optimizer converts gradients to
    Hartree/Angstrom and performs all geometry optimization in Angstrom.

    The dimensionally consistent smooth upper-envelope objective is

        (E1 + E2) / 2 + 0.5 * sqrt((E1 - E2)**2 + epsilon**2)

    subject to one or more exact distance constraints. Away from the smoothing
    region this is exactly max(E1, E2), so raising the lower-energy state never
    reduces the objective. The factor 0.5 follows from the identity
    max(E1, E2) = (E1 + E2) / 2 + abs(E1 - E2) / 2.
    """

    def __init__(self):
        super().__init__()
        self.gap_smoothing = 1.0e-6  # Hartree
        self.distance_constraints = []
        # Legacy first-constraint attributes retained for existing callers.
        self.constraint_atom_i = None
        self.constraint_atom_j = None
        self.target_distance = None
        self.constraint_tolerance = None

        self.optimization_gradient = None
        self.objective_value = None
        self.energy_gap = None
        self.average_energy = None
        self.gap_penalty = None
        self.energy_gradient = None
        self.gap_gradient = None

        self.accepted_structure = None
        self.accepted_gradient = None
        self.accepted_objective = None
        self.accepted_energy_1 = None
        self.accepted_energy_2 = None
        self.accepted_energy_1_list = []
        self.accepted_energy_2_list = []
        self.last_accepted_step = None

        self.trust_radius = None
        self.min_trust_radius = 1.0e-5
        # Parsed Q-Chem energies are typically printed to about 1e-8 Hartree.
        self.objective_acceptance_tolerance = 1.0e-8
        self.max_inverse_hessian_condition = 1.0e8
        self.rejected_steps = 0
        self.last_trial_accepted = None

    @staticmethod
    def _validate_distance_constraint(atom_i, atom_j, target_distance):
        if atom_i == atom_j:
            raise ValueError("Distance constraint requires two different atoms")
        if target_distance <= 0:
            raise ValueError("Target distance must be positive")
        return int(atom_i), int(atom_j), float(target_distance)

    def set_distance_constraint(self, atom_i, atom_j, target_distance):
        constraint = self._validate_distance_constraint(
            atom_i, atom_j, target_distance
        )
        self.distance_constraints = [constraint]
        (
            self.constraint_atom_i,
            self.constraint_atom_j,
            self.target_distance,
        ) = constraint

    def add_distance_constraint(self, atom_i, atom_j, target_distance):
        constraint = self._validate_distance_constraint(
            atom_i, atom_j, target_distance
        )
        if not self.distance_constraints:
            self.set_distance_constraint(*constraint)
            return
        self.distance_constraints.append(constraint)

    def _require_constraint(self):
        if not self.distance_constraints:
            raise RuntimeError("Distance constraint has not been configured")

    def _constraint_gradients(self, structure):
        self._require_constraint()
        gradients = []
        distances = []
        for atom_i, atom_j, _ in self.distance_constraints:
            if (
                atom_i < 0
                or atom_j < 0
                or atom_i >= len(structure)
                or atom_j >= len(structure)
            ):
                raise IndexError("Distance-constraint atom index is out of range")

            vector = structure[atom_i] - structure[atom_j]
            distance = np.linalg.norm(vector)
            if distance < 1.0e-12:
                raise ValueError("Cannot constrain two atoms at the same position")

            direction = vector / distance
            gradient = np.zeros_like(structure, dtype=float)
            gradient[atom_i] = direction
            gradient[atom_j] = -direction
            gradients.append(gradient)
            distances.append(distance)
        return np.asarray(gradients), np.asarray(distances)

    def _constraint_gradient(self, structure):
        """Return the first constraint for backward compatibility."""
        gradients, distances = self._constraint_gradients(structure)
        return gradients[0], distances[0]

    def project_to_constraint_tangent(self, vector, structure=None):
        if structure is None:
            structure = self.state_1.inp.molecule.return_xyz_list().astype(float)
        gradients, _ = self._constraint_gradients(structure)
        jacobian = gradients.reshape(len(gradients), -1)
        vector_flat = np.asarray(vector, dtype=float).ravel()
        gram = jacobian @ jacobian.T
        multipliers = np.linalg.pinv(gram) @ (jacobian @ vector_flat)
        projected = vector_flat - jacobian.T @ multipliers
        return projected.reshape(np.asarray(vector).shape)

    def enforce_distance_constraint(self, structure):
        structure = np.array(structure, dtype=float, copy=True)
        targets = np.asarray(
            [constraint[2] for constraint in self.distance_constraints]
        )
        for _ in range(25):
            gradients, distances = self._constraint_gradients(structure)
            residual = distances - targets
            if np.max(np.abs(residual)) < 1.0e-12:
                break
            jacobian = gradients.reshape(len(gradients), -1)
            gram = jacobian @ jacobian.T
            correction = -jacobian.T @ (np.linalg.pinv(gram) @ residual)
            structure += correction.reshape(structure.shape)
        else:
            raise RuntimeError("Distance-constraint retraction did not converge")
        return structure

    def _set_structure(self, structure):
        self.state_1.inp.molecule.replace_new_xyz(structure)
        self.state_2.inp.molecule.replace_new_xyz(structure)

    def restore_accepted_structure(self):
        """Restore the last evaluated geometry whose objective was accepted."""
        if self.accepted_structure is None:
            raise RuntimeError("No accepted constrained-MECP structure is available")
        self._set_structure(self.accepted_structure)

    def read_init_structure(self):
        super().read_init_structure()
        structure = self.state_1.inp.molecule.return_xyz_list().astype(float)
        self._set_structure(self.enforce_distance_constraint(structure))

    def calc_new_gradient(self):
        energy_1 = self.state_1.out.ene
        energy_2 = self.state_2.out.ene
        if energy_1 is None or energy_2 is None:
            raise ValueError(
                "Both state energies are required for constrained-MECP optimization"
            )
        if self.state_1.out.force is None or self.state_2.out.force is None:
            raise ValueError(
                "Both state gradients are required for constrained-MECP optimization"
            )

        gradient_1 = (
            np.asarray(self.state_1.out.force, dtype=float) * BOHR_PER_ANGSTROM
        )
        gradient_2 = (
            np.asarray(self.state_2.out.force, dtype=float) * BOHR_PER_ANGSTROM
        )
        if gradient_1.shape != gradient_2.shape:
            raise ValueError("State gradients have different shapes")

        self.energy_gap = energy_1 - energy_2
        self.average_energy = 0.5 * (energy_1 + energy_2)
        average_gradient = 0.5 * (gradient_1 + gradient_2)
        delta_gradient = gradient_1 - gradient_2
        smoothed_gap = np.sqrt(
            self.energy_gap**2 + self.gap_smoothing**2
        )
        self.gap_penalty = 0.5 * smoothed_gap
        gap_derivative = 0.5 * self.energy_gap / smoothed_gap
        raw_gap_gradient = gap_derivative * delta_gradient
        structure = self.state_1.inp.molecule.return_xyz_list().astype(float)
        self.energy_gradient = self.project_to_constraint_tangent(
            average_gradient, structure
        )
        self.gap_gradient = self.project_to_constraint_tangent(
            raw_gap_gradient, structure
        )
        self.optimization_gradient = self.energy_gradient + self.gap_gradient
        self.objective_value = self.average_energy + self.gap_penalty

        # Compatibility for existing diagnostics and plotting helpers.
        self.parallel_gradient = self.energy_gradient
        self.orthogonal_gradient = self.gap_gradient
        return self.optimization_gradient

    def _reset_inverse_hessian(self, size, scale=1.0):
        self.inv_hess = np.eye(size) * scale

    def _update_inverse_hessian(self, step, gradient_change):
        step = step.ravel()
        gradient_change = gradient_change.ravel()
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
        if (
            not np.isfinite(condition)
            or condition > self.max_inverse_hessian_condition
        ):
            denominator = max(
                float(np.dot(gradient_change, gradient_change)), 1.0e-20
            )
            scale = max(curvature / denominator, 1.0e-8)
            self._reset_inverse_hessian(len(step), scale=scale)

    def process_current_evaluation(self):
        """Accept or reject an evaluated trial geometry."""
        if self.optimization_gradient is None or self.objective_value is None:
            raise RuntimeError(
                "calc_new_gradient() must run before evaluating a trial"
            )

        structure = self.state_1.inp.molecule.return_xyz_list().astype(float)
        gradient = np.array(self.optimization_gradient, copy=True)

        if self.trust_radius is None:
            self.trust_radius = float(self.max_stepsize)

        if self.accepted_structure is None:
            self._reset_inverse_hessian(gradient.size)
            accepted_step = None
        else:
            tolerance = self.objective_acceptance_tolerance
            if self.objective_value > self.accepted_objective + tolerance:
                self.rejected_steps += 1
                self.last_trial_accepted = False
                self.trust_radius = max(
                    self.min_trust_radius, 0.5 * self.trust_radius
                )
                print(
                    "Rejected constrained-MECP trial: "
                    f"objective={self.objective_value:.10f} Ha > "
                    f"accepted={self.accepted_objective:.10f} Ha; "
                    f"new trust radius={self.trust_radius:.5e} Angstrom"
                )
                self._set_structure(self.accepted_structure)
                return False

            accepted_step = structure - self.accepted_structure
            gradient_change = gradient - self.accepted_gradient
            self._update_inverse_hessian(accepted_step, gradient_change)

            step_norm = np.linalg.norm(accepted_step)
            if step_norm >= 0.8 * self.trust_radius:
                self.trust_radius = min(
                    float(self.max_stepsize), 1.2 * self.trust_radius
                )

        self.accepted_structure = np.array(structure, copy=True)
        self.accepted_gradient = gradient
        self.accepted_objective = float(self.objective_value)
        self.accepted_energy_1 = float(self.state_1.out.ene)
        self.accepted_energy_2 = float(self.state_2.out.ene)
        self.accepted_energy_1_list.append(self.accepted_energy_1)
        self.accepted_energy_2_list.append(self.accepted_energy_2)
        self.last_accepted_step = accepted_step
        self.last_trial_accepted = True
        return True

    def update_structure(self):
        """Propose the next exactly constrained trial geometry."""
        if self.accepted_structure is None or self.accepted_gradient is None:
            raise RuntimeError("No accepted constrained-MECP evaluation is available")

        gradient = self.accepted_gradient.ravel()
        if self.inv_hess is None:
            self._reset_inverse_hessian(len(gradient))

        step = (-self.inv_hess @ gradient).reshape(
            self.accepted_structure.shape
        )
        step = self.project_to_constraint_tangent(
            step, self.accepted_structure
        )

        # Fall back to projected steepest descent if BFGS loses descent.
        if np.sum(self.accepted_gradient * step) >= 0:
            step = -self.accepted_gradient

        step_norm = np.linalg.norm(step)
        if step_norm > self.trust_radius:
            step *= self.trust_radius / step_norm

        candidate = self.enforce_distance_constraint(
            self.accepted_structure + step
        )
        self._set_structure(candidate)
        return candidate - self.accepted_structure

    def check_convergence(self):
        if self.accepted_structure is None or self.accepted_gradient is None:
            return False

        _, distances = self._constraint_gradients(self.accepted_structure)
        targets = np.asarray(
            [constraint[2] for constraint in self.distance_constraints]
        )
        constraint_error = float(np.max(np.abs(distances - targets)))
        gradient_max = float(np.max(np.abs(self.accepted_gradient)))
        if self.last_accepted_step is None:
            displacement_max = np.inf
        else:
            displacement_max = float(
                np.max(np.linalg.norm(self.last_accepted_step, axis=1))
            )

        constraint_tolerance = (
            self.constraint_tolerance
            if self.constraint_tolerance is not None
            else self.disp_tol
        )
        converged = (
            gradient_max < self.grad_tol
            and displacement_max < self.disp_tol
            and constraint_error < constraint_tolerance
        )
        print(
            "Constrained-MECP convergence: "
            f"average energy={0.5 * (self.accepted_energy_1 + self.accepted_energy_2):.10f} Ha; "
            f"gap={abs(self.accepted_energy_1 - self.accepted_energy_2):.5e} Ha; "
            f"smooth max correction={0.5 * np.sqrt((self.accepted_energy_1 - self.accepted_energy_2) ** 2 + self.gap_smoothing ** 2):.5e} Ha; "
            f"projected gradient max={gradient_max:.5e} Ha/Angstrom "
            f"(< {self.grad_tol:.5e}); "
            f"displacement max={displacement_max:.5e} Angstrom "
            f"(< {self.disp_tol:.5e}); "
            f"constraint error={constraint_error:.5e} Angstrom "
            f"(< {constraint_tolerance:.5e}); "
            f"trust radius={self.trust_radius:.5e} Angstrom"
        )
        return converged




class constrained_mecp(constrained_upper_envelope):
    """Constrained minimum-energy crossing point (Harvey-type, exact constraints).

    At fixed interatomic distance(s) R_k = R_k0, locate

        min  Ebar = (E1 + E2)/2   subject to   E1 = E2,  R_k = R_k0 .

    (The former implementation minimized the smooth upper envelope
    max(E1, E2); when the upper state has its own constrained minimum away from
    the seam, that minimum -- not a crossing point -- is returned.  The old
    objective is kept as ``constrained_upper_envelope``.)

    Step = seam-restoring normal step  -(E1 - E2) d / |d|^2  along
    d = P_c (g1 - g2)  (P_c: projector onto the constraint tangent space) plus
    a BFGS / trust-region step on the seam-tangent gradient
    g_t = P_d P_c (g1 + g2)/2.  Acceptance uses the exact-penalty merit
    Ebar + mu |E1 - E2|.  Convergence requires |E1 - E2| < gap_tol and
    max|g_t| < grad_tol together with the displacement and constraint criteria.
    """

    def __init__(self):
        super().__init__()
        self.merit_penalty = 10.0
        self.normal_fraction = 0.8
        self.gap_tol = 1.0e-5              # Hartree
        self.stall_window = 4
        self.stall_tol = 1.0e-7
        self.loose_grad_tol = 3.0e-3       # Ha/Angstrom, energy-stall acceptance
        self.energy_stall_tol = 2.0e-5     # Ha
        self.energy_stall_window = 3
        self.stalled = False
        self.convergence_mode = None
        self.difference_gradient = None
        self.accepted_difference_gradient = None
        self.accepted_gap = None
        self.accepted_merit_list = []
        self.accepted_average_list = []
        self._bfgs_scaled = False

    def calc_new_gradient(self):
        e1 = self.state_1.out.ene
        e2 = self.state_2.out.ene
        if e1 is None or e2 is None:
            raise ValueError("Both state energies are required for constrained-MECP optimization")
        if self.state_1.out.force is None or self.state_2.out.force is None:
            raise ValueError("Both state gradients are required for constrained-MECP optimization")
        g1 = np.asarray(self.state_1.out.force, dtype=float) * BOHR_PER_ANGSTROM
        g2 = np.asarray(self.state_2.out.force, dtype=float) * BOHR_PER_ANGSTROM
        structure = self.state_1.inp.molecule.return_xyz_list().astype(float)

        self.energy_gap = float(e1 - e2)
        self.average_energy = 0.5 * float(e1 + e2)
        d = self.project_to_constraint_tangent(g1 - g2, structure)
        dd = float(np.sum(d * d))
        if dd < 1.0e-20:
            raise ValueError("State gradients are indistinguishable within the constraint tangent space")
        gbar = self.project_to_constraint_tangent(0.5 * (g1 + g2), structure)
        self.difference_gradient = d
        self.tangent_gradient = gbar - d * (float(np.sum(gbar * d)) / dd)
        self.merit_value = self.average_energy + self.merit_penalty * abs(self.energy_gap)

        self.optimization_gradient = self.tangent_gradient
        self.objective_value = self.merit_value
        self.energy_gradient = gbar
        self.gap_gradient = d
        self.gap_penalty = self.merit_penalty * abs(self.energy_gap)
        self.parallel_gradient = self.tangent_gradient
        self.orthogonal_gradient = d
        return self.tangent_gradient

    def process_current_evaluation(self):
        accepted = super().process_current_evaluation()
        if accepted:
            self.accepted_difference_gradient = np.array(self.difference_gradient, copy=True)
            self.accepted_gap = float(self.energy_gap)
            self.accepted_merit_list.append(float(self.objective_value))
            self.accepted_average_list.append(float(self.average_energy))
        return accepted

    def _project_seam_tangent(self, vector, d):
        v = self.project_to_constraint_tangent(vector, self.accepted_structure)
        v = v - d * (float(np.sum(v * d)) / float(np.sum(d * d)))
        return self.project_to_constraint_tangent(v, self.accepted_structure)

    def update_structure(self):
        if self.accepted_structure is None or self.accepted_gradient is None:
            raise RuntimeError("No accepted constrained-MECP evaluation is available")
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
        self._set_structure(candidate)
        return candidate - self.accepted_structure

    def _update_inverse_hessian(self, step, gradient_change):
        s = np.asarray(step, dtype=float).ravel()
        y = np.asarray(gradient_change, dtype=float).ravel()
        curv = float(np.dot(s, y))
        if not self._bfgs_scaled and np.isfinite(curv) and curv > 1.0e-10:
            self._reset_inverse_hessian(len(s), scale=curv / max(float(np.dot(y, y)), 1.0e-20))
            self._bfgs_scaled = True
        super()._update_inverse_hessian(step, gradient_change)

    def check_convergence(self):
        if self.accepted_structure is None or self.accepted_gradient is None:
            return False
        _, distances = self._constraint_gradients(self.accepted_structure)
        targets = np.asarray([c[2] for c in self.distance_constraints])
        constraint_error = float(np.max(np.abs(distances - targets)))
        gradient_max = float(np.max(np.abs(self.accepted_gradient)))
        displacement_max = (np.inf if self.last_accepted_step is None
                            else float(np.max(np.linalg.norm(self.last_accepted_step, axis=1))))
        tol_c = self.constraint_tolerance if self.constraint_tolerance is not None else self.disp_tol
        gap = abs(self.accepted_gap)
        converged = (gap < self.gap_tol and gradient_max < self.grad_tol
                     and displacement_max < self.disp_tol and constraint_error < tol_c)
        self.convergence_mode = "tight" if converged else None
        eb = self.accepted_average_list
        if (not converged and gap < self.gap_tol and constraint_error < tol_c
                and gradient_max < self.loose_grad_tol and len(eb) > self.energy_stall_window
                and (eb[-1 - self.energy_stall_window] - eb[-1]) < self.energy_stall_tol):
            converged = True
            self.convergence_mode = "energy"
            print(f"Constrained-MECP: accepted by the energy-stall criterion (|g_t|max {gradient_max:.2e} Ha/A, "
                  f"dEbar over last {self.energy_stall_window} accepted steps "
                  f"{eb[-1 - self.energy_stall_window] - eb[-1]:.2e} Ha)")
        self.stalled = False
        m = self.accepted_merit_list
        if (not converged and len(m) > self.stall_window
                and (m[-1 - self.stall_window] - m[-1]) < self.stall_tol
                and self.trust_radius <= 4.0 * self.min_trust_radius):
            self.stalled = True
        print(
            "Constrained-MECP convergence: "
            f"Ebar={self.accepted_average_list[-1]:.10f} Ha; "
            f"E1={self.accepted_energy_1:.10f} Ha; E2={self.accepted_energy_2:.10f} Ha; "
            f"gap={gap:.5e} Ha (< {self.gap_tol:.5e}); "
            f"seam-tangent gradient max={gradient_max:.5e} Ha/Angstrom (< {self.grad_tol:.5e}); "
            f"displacement max={displacement_max:.5e} Angstrom (< {self.disp_tol:.5e}); "
            f"constraint error={constraint_error:.5e} Angstrom; merit={m[-1]:.10f} Ha; "
            f"trust radius={self.trust_radius:.5e} Angstrom; converged={converged}; stalled={self.stalled}"
        )
        if self.stalled:
            print("Constrained-MECP stalled: merit no longer decreases; stopping at the best merit point")
        return converged or self.stalled


# Backward-compatible alias.
constrained_minimum_gap = constrained_mecp


class mecp_soc(mecp):
    def __init__(self):
        super(mecp_soc, self).__init__()
        self.different_type = "soc"
    def generate_new_inp(self):
        path = self.out_path
        self.state_1.job_name = "{}{}_job{}.inp".format(self.prefix,self.state_1._spin,self.job_num)
        job = os.path.join(path, self.state_1.job_name)
        out = open(job,"w")
        out.write(self.state_1.inp.molecule.return_output_format()+self.state_1.inp.remain_texts)

    def check_convergence(self):
        """
        Check convergence for SOC MECP optimization based on:
        - Energy change in spin-adiabatic energy (E_adiab)
        - Gradient norm (total gradient)
        - Structure displacement
        """
        # Current energy
        current_energy = self.state_1.out.final_adiabatic_ene  # spin-adiabatic energy from output
        current_structure = self.state_1.inp.molecule.return_xyz_list().astype(float).flatten()
        if hasattr(self, "last_adiabatic_energy"):
            delta_E = abs(current_energy - self.last_adiabatic_energy)
        else:
            delta_E = np.inf
        grad_norm = np.linalg.norm(self.parallel_gradient + self.orthogonal_gradient)
        if self.last_structure is not None:
            last_structure = self.last_structure
            displacement = np.linalg.norm(current_structure - last_structure)
        else:
            displacement = np.inf
        self.last_adiabatic_energy = current_energy

        converged_flags = [
            delta_E < self.energy_tol,
            grad_norm < self.grad_tol,
            displacement < self.disp_tol,
        ]
        is_converged = sum(converged_flags) >= 2
        print(f"[SOC] Energy change: {delta_E:.5e}, Converged? {delta_E < self.energy_tol};")
        print(f"[SOC] Gradient norm: {grad_norm:.5e}, Converged? {grad_norm < self.grad_tol};")
        print(f"[SOC] Displacement: {displacement:.5e}, Converged? {displacement < self.disp_tol}.\n")
        return is_converged

    def read_output(self):
        path = self.out_path
        self.state_1.out = qchem_out_force()
        self.state_2.out = qchem_out_force()

        self.state_1.job_name = "{}{}_job{}.out".format(self.prefix, self.state_1._spin, self.job_num)
        print(f"Reading output file: {os.path.join(path,self.state_1.job_name)}")
        self.state_1.out.read_file(os.path.join(path,self.state_1.job_name), self_check=False, different_type=self.different_type)
        self.job_num += 1
        from chemlab.util.file_system import qchem_out_soc
        tem_out = qchem_out_soc()
        tem_out.read_file(os.path.join(path,self.state_1.job_name))
        self.state_1.out.final_adiabatic_ene = tem_out.final_adiabatic_ene
        self.state_1.out.final_soc_ene = tem_out.final_soc_ene
        self.state_1.out._e1 = tem_out._e1
        self.state_1.out._e2 = tem_out._e2
        self.state_1.out.final_vsoc_ene = tem_out.final_vsoc_ene
        self.state_1.out.ene = self.state_1.out.final_adiabatic_ene
        self.state_2.out.ene = self.state_1.out.final_adiabatic_ene +  self.state_1.out.final_soc_ene
        self.state_1.ene_list.append(self.state_1.out.final_adiabatic_ene)
        self.state_2.ene_list.append(self.state_1.out.final_adiabatic_ene + self.state_1.out.final_soc_ene)

        prefactor_1 = 0.5 * (1 - (self.state_1.out._e1 - self.state_1.out._e2)/self.state_1.out.final_soc_ene)
        prefactor_2 = 0.5 * (1 + (self.state_1.out._e1 - self.state_1.out._e2) / self.state_1.out.final_soc_ene)


        F_1 = self.state_1.out.force_e1/prefactor_1
        F_2 = self.state_1.out.force_e2/prefactor_2
        self.state_1.out.force = self.state_1.out.force
        self.state_2.out.force = - self.state_1.out.force +  F_1 + F_2
        # E_- = 1/2 (E_1+E_2 - E_soc) E_+ = 1/2(E_1 + E_2 + E_soc)
        # F_- = 0.5 * (1 - (E1-E2) / E_soc) F_1 + 0.5 * (1 + (E1-E2) / E_soc) F_2 - c_3 F_soc E_
        # F_+ = 0.5 * (1 + (E1-E2) / E_soc) F_1 + 0.5 * (1 - (E1-E2) / E_soc) F_2 + c_3 F_soc E_

        self.state_1.out.force = self.state_1.out.force.T
        self.state_2.out.force = self.state_2.out.force.T

        self.state_1.gradient_list.append(self.state_1.out.force)
        self.state_2.gradient_list.append(self.state_2.out.force)

class mol_state(object):
    def __init__(self):
        self.read = False
        self.spin = 1
    @property
    def _spin(self):
        return SPIN_REF[self.spin]
