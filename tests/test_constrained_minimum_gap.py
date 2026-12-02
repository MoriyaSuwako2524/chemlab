from types import SimpleNamespace

import numpy as np

from chemlab.util.mecp import BOHR_PER_ANGSTROM, constrained_mecp


class FakeMolecule:
    def __init__(self, coordinates):
        self.coordinates = np.asarray(coordinates, dtype=float)

    def return_xyz_list(self):
        return np.array(self.coordinates, copy=True)

    def replace_new_xyz(self, coordinates):
        self.coordinates = np.asarray(coordinates, dtype=float)


def make_optimizer():
    optimizer = constrained_mecp()
    coordinates = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    optimizer.state_1.inp = SimpleNamespace(
        molecule=FakeMolecule(coordinates)
    )
    optimizer.state_2.inp = SimpleNamespace(
        molecule=FakeMolecule(coordinates)
    )
    optimizer.state_1.out = SimpleNamespace()
    optimizer.state_2.out = SimpleNamespace()
    optimizer.set_distance_constraint(0, 1, 1.5)
    optimizer.max_stepsize = 0.05
    optimizer.converge_limit = 1.0e-5
    return optimizer


def set_evaluation(optimizer, energy_1, energy_2, gradient_1, gradient_2):
    optimizer.state_1.out.ene = energy_1
    optimizer.state_2.out.ene = energy_2
    optimizer.state_1.out.force = np.asarray(gradient_1, dtype=float)
    optimizer.state_2.out.force = np.asarray(gradient_2, dtype=float)


def test_distance_constraint_retraction_preserves_midpoint():
    optimizer = make_optimizer()
    structure = optimizer.state_1.inp.molecule.return_xyz_list()
    structure[1, 0] = 2.0
    midpoint_before = 0.5 * (structure[0] + structure[1])

    constrained = optimizer.enforce_distance_constraint(structure)

    assert np.isclose(np.linalg.norm(constrained[0] - constrained[1]), 1.5)
    assert np.allclose(0.5 * (constrained[0] + constrained[1]), midpoint_before)


def test_gap_gradient_converts_units_and_projects_constraint_direction():
    optimizer = make_optimizer()
    gradient_1 = np.zeros((3, 3))
    gradient_2 = np.zeros((3, 3))

    # This component is exactly normal to the fixed-distance surface.
    gradient_1[0, 0] = -1.0
    gradient_1[1, 0] = 1.0
    # This component is tangent and must survive projection.
    gradient_1[2, 1] = 2.0
    set_evaluation(
        optimizer,
        energy_1=-10.0,
        energy_2=-10.01,
        gradient_1=gradient_1,
        gradient_2=gradient_2,
    )

    projected = optimizer.calc_new_gradient()
    constraint_gradient, _ = optimizer._constraint_gradient(
        optimizer.state_1.inp.molecule.return_xyz_list()
    )

    assert np.isclose(np.sum(projected * constraint_gradient), 0.0)
    smooth_gap = np.sqrt(0.01**2 + optimizer.gap_smoothing**2)
    expected_y = (1.0 + 0.5 * (0.01 / smooth_gap) * 2.0) * BOHR_PER_ANGSTROM
    assert np.isclose(projected[2, 1], expected_y)
    assert np.isclose(
        optimizer.objective_value,
        -10.005 + 0.5 * smooth_gap,
    )


def test_uphill_trial_is_rejected_and_trust_radius_shrinks():
    optimizer = make_optimizer()
    gradient_1 = np.zeros((3, 3))
    gradient_1[2, 1] = 1.0
    gradient_2 = np.zeros((3, 3))

    set_evaluation(optimizer, -10.0, -10.01, gradient_1, gradient_2)
    optimizer.calc_new_gradient()
    assert optimizer.process_current_evaluation()
    accepted_structure = np.array(optimizer.accepted_structure, copy=True)
    optimizer.update_structure()

    set_evaluation(optimizer, -9.99, -10.01, gradient_1, gradient_2)
    optimizer.calc_new_gradient()
    assert not optimizer.process_current_evaluation()

    restored = optimizer.state_1.inp.molecule.return_xyz_list()
    assert np.allclose(restored, accepted_structure)
    assert np.isclose(optimizer.trust_radius, 0.025)
    assert optimizer.rejected_steps == 1


def test_proposed_step_remains_exactly_constrained():
    optimizer = make_optimizer()
    gradient_1 = np.zeros((3, 3))
    gradient_1[2, 1] = 1.0
    gradient_2 = np.zeros((3, 3))
    set_evaluation(optimizer, -10.0, -10.01, gradient_1, gradient_2)

    optimizer.calc_new_gradient()
    optimizer.process_current_evaluation()
    optimizer.update_structure()

    structure = optimizer.state_1.inp.molecule.return_xyz_list()
    assert np.isclose(np.linalg.norm(structure[0] - structure[1]), 1.5)
    assert np.linalg.norm(structure - optimizer.accepted_structure) <= 0.05 + 1e-12


def test_two_distance_constraints_are_exact_and_projected():
    optimizer = make_optimizer()
    optimizer.add_distance_constraint(0, 2, 1.0)
    structure = optimizer.state_1.inp.molecule.return_xyz_list()
    structure[1] += np.array([0.4, 0.2, -0.1])
    structure[2] += np.array([-0.2, 0.5, 0.3])

    constrained = optimizer.enforce_distance_constraint(structure)
    gradients, distances = optimizer._constraint_gradients(constrained)
    trial = np.arange(constrained.size, dtype=float).reshape(constrained.shape)
    projected = optimizer.project_to_constraint_tangent(trial, constrained)

    assert np.allclose(distances, [1.5, 1.0], atol=1.0e-12)
    assert np.allclose(
        gradients.reshape(2, -1) @ projected.ravel(),
        np.zeros(2),
        atol=1.0e-12,
    )


def test_convergence_does_not_require_zero_energy_gap():
    optimizer = make_optimizer()
    optimizer.accepted_structure = (
        optimizer.state_1.inp.molecule.return_xyz_list()
    )
    optimizer.accepted_gradient = np.zeros((3, 3))
    optimizer.accepted_energy_1 = -10.0
    optimizer.accepted_energy_2 = -9.9
    optimizer.last_accepted_step = np.zeros((3, 3))
    optimizer.trust_radius = 0.01

    assert optimizer.check_convergence()


def test_common_state_gradient_lowers_average_energy():
    optimizer = make_optimizer()
    common_gradient = np.zeros((3, 3))
    common_gradient[2, 1] = 1.0
    set_evaluation(
        optimizer,
        energy_1=-10.0,
        energy_2=-10.1,
        gradient_1=common_gradient,
        gradient_2=common_gradient,
    )

    projected = optimizer.calc_new_gradient()

    assert np.isclose(projected[2, 1], BOHR_PER_ANGSTROM)


def test_synthetic_objective_does_not_force_zero_gap():
    optimizer = make_optimizer()
    optimizer.state_1.inp.molecule.coordinates[2, 1] = 0.2
    optimizer.state_2.inp.molecule.coordinates[2, 1] = 0.2

    converged = False
    for _ in range(50):
        structure = optimizer.state_1.inp.molecule.return_xyz_list()
        coordinate = structure[2, 1]
        average_energy = 0.5 * (coordinate - 1.0) ** 2
        gap = coordinate
        average_gradient = coordinate - 1.0
        gradient_1 = np.zeros((3, 3))
        gradient_2 = np.zeros((3, 3))
        gradient_1[2, 1] = average_gradient + 0.5
        gradient_2[2, 1] = average_gradient - 0.5
        set_evaluation(
            optimizer,
            energy_1=average_energy + 0.5 * gap,
            energy_2=average_energy - 0.5 * gap,
            gradient_1=gradient_1 / BOHR_PER_ANGSTROM,
            gradient_2=gradient_2 / BOHR_PER_ANGSTROM,
        )

        optimizer.calc_new_gradient()
        accepted = optimizer.process_current_evaluation()
        if accepted and optimizer.check_convergence():
            converged = True
            break
        optimizer.update_structure()

    structure = optimizer.accepted_structure
    assert converged
    assert np.isclose(structure[2, 1], 0.5, atol=1.0e-5)
    assert np.isclose(np.linalg.norm(structure[0] - structure[1]), 1.5)
