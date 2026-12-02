from types import SimpleNamespace

import numpy as np

from chemlab.util.mecp import BOHR_PER_ANGSTROM
from chemlab.util.robust_mecp import robust_mecp


class FakeMolecule:
    def __init__(self, coordinates):
        self.coordinates = np.asarray(coordinates, dtype=float)

    def return_xyz_list(self):
        return np.array(self.coordinates, copy=True)

    def replace_new_xyz(self, coordinates):
        self.coordinates = np.asarray(coordinates, dtype=float)


def make_optimizer(x=0.2, y=0.0):
    optimizer = robust_mecp()
    coordinates = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [x, y, 0.0]]
    )
    optimizer.state_1.inp = SimpleNamespace(
        molecule=FakeMolecule(coordinates)
    )
    optimizer.state_2.inp = SimpleNamespace(
        molecule=FakeMolecule(coordinates)
    )
    optimizer.state_1.out = SimpleNamespace()
    optimizer.state_2.out = SimpleNamespace()
    optimizer.max_stepsize = 0.1
    optimizer.converge_limit = 1.0e-5
    return optimizer


def set_synthetic_evaluation(optimizer):
    coordinates = optimizer.state_1.inp.molecule.return_xyz_list()
    x, y = coordinates[2, :2]

    # The crossing seam is x=0, and its minimum is y=1.
    average_energy = 0.5 * (y - 1.0) ** 2 + 0.05 * x**2
    gap = x
    average_gradient = np.zeros_like(coordinates)
    average_gradient[2, 0] = 0.1 * x
    average_gradient[2, 1] = y - 1.0
    difference_gradient = np.zeros_like(coordinates)
    difference_gradient[2, 0] = 1.0
    gradient_1 = average_gradient + 0.5 * difference_gradient
    gradient_2 = average_gradient - 0.5 * difference_gradient

    optimizer.state_1.out.ene = average_energy + 0.5 * gap
    optimizer.state_2.out.ene = average_energy - 0.5 * gap
    optimizer.state_1.out.force = gradient_1 / BOHR_PER_ANGSTROM
    optimizer.state_2.out.force = gradient_2 / BOHR_PER_ANGSTROM


def test_gradient_units_and_tangent_projection():
    optimizer = make_optimizer(x=0.2, y=0.25)
    set_synthetic_evaluation(optimizer)

    tangent = optimizer.calc_new_gradient()

    assert np.isclose(optimizer.energy_gap, 0.2)
    assert np.isclose(tangent[2, 0], 0.0)
    assert np.isclose(tangent[2, 1], -0.75)
    assert np.isclose(
        np.sum(tangent * optimizer.difference_gradient), 0.0
    )


def test_normal_step_reduces_linearized_energy_gap():
    optimizer = make_optimizer(x=0.02, y=1.0)
    set_synthetic_evaluation(optimizer)
    optimizer.calc_new_gradient()
    assert optimizer.process_current_evaluation()

    optimizer.update_structure()
    candidate = optimizer.state_1.inp.molecule.return_xyz_list()

    assert abs(candidate[2, 0]) < 0.02
    assert np.linalg.norm(candidate - optimizer.accepted_structure) <= 0.1


def test_uphill_merit_trial_is_rejected_and_restored():
    optimizer = make_optimizer(x=0.02, y=0.0)
    set_synthetic_evaluation(optimizer)
    optimizer.calc_new_gradient()
    assert optimizer.process_current_evaluation()
    accepted = np.array(optimizer.accepted_structure, copy=True)
    optimizer.update_structure()

    optimizer.state_1.out.ene = 1.0
    optimizer.state_2.out.ene = 1.0
    zero_gradient = np.zeros_like(accepted)
    zero_gradient[2, 0] = 0.5
    optimizer.state_1.out.force = zero_gradient / BOHR_PER_ANGSTROM
    optimizer.state_2.out.force = -zero_gradient / BOHR_PER_ANGSTROM
    optimizer.calc_new_gradient()

    assert not optimizer.process_current_evaluation()
    assert np.allclose(
        optimizer.state_1.inp.molecule.return_xyz_list(), accepted
    )
    assert np.isclose(optimizer.trust_radius, 0.05)


def test_synthetic_mecp_converges_to_minimum_on_crossing_seam():
    optimizer = make_optimizer(x=0.2, y=-0.5)
    converged = False

    for _ in range(250):
        set_synthetic_evaluation(optimizer)
        optimizer.calc_new_gradient()
        accepted = optimizer.process_current_evaluation()
        if accepted and optimizer.check_convergence():
            converged = True
            break
        optimizer.update_structure()

    assert converged
    x, y = optimizer.accepted_structure[2, :2]
    assert abs(x) < optimizer.energy_tol
    assert np.isclose(y, 1.0, atol=2.0e-4)
    assert np.linalg.norm(optimizer.accepted_tangent_gradient) < optimizer.grad_tol


def test_convergence_requires_all_three_criteria():
    optimizer = make_optimizer(x=0.0, y=1.0)
    set_synthetic_evaluation(optimizer)
    optimizer.calc_new_gradient()
    optimizer.process_current_evaluation()
    optimizer.last_accepted_step = np.zeros((3, 3))
    assert optimizer.check_convergence()

    optimizer.accepted_energy_1 += 1.0e-3
    assert not optimizer.check_convergence()
