"""Constrained optimization on the upper spin-adiabatic (SA-UKS) surface.

At a fixed set of interatomic distances, minimize E_plus = E_adiab^+ using the
exact-constraint trust-region/BFGS machinery of ``constrained_mecp``. With
E1 := E_minus and E2 := E_plus the smooth-max objective of ``constrained_mecp``,

    (E1 + E2)/2 + 0.5*sqrt((E1 - E2)**2 + eps**2)  ==  E_plus   (gap >> eps),

so no new optimizer logic is needed. One custom Q-Chem SOC job (rem 2094=10,
2095=0, 2096=2, JOB_TYPE=force) per evaluation supplies E_adiab^-, the SOC gap
and the three gradient blocks from which the E_plus gradient is rebuilt exactly
as in ``robust_mecp_soc``.

SMD note: the SOC module prints E1/E2/E_adiab as G_ENP (no CDS term) while the
printed gradients already contain the CDS gradient once. The parsed energies are
therefore shifted by G_CDS so energies and gradients refer to the same G(tot).
"""

import os
import re

import numpy as np

from chemlab.util.file_system import qchem_out_force, qchem_out_soc
from chemlab.util.mecp import Hartree_to_kcal, constrained_upper_envelope as constrained_mecp

_CDS_PATTERN = re.compile(r"G_CDS\s*=\s*(-?\d+\.\d+)\s*kcal/mol")


class constrained_soc(constrained_mecp):
    def __init__(self):
        super().__init__()
        self.different_type = "soc"
        self.diabatic_energy_1 = None
        self.diabatic_energy_2 = None
        self.soc_coupling = None
        self.cds_energy = 0.0  # Hartree, SMD only (diagnostic)
        # Since the D23 fix (2026-11-07) the SOC module already reports G_tot = G_ENP + G_CDS;
        # set True only for outputs of the pre-D23 binary.
        self.add_cds_to_energies = False
        self.diabatic_gradient_1 = None
        self.diabatic_gradient_2 = None
        self.lower_energy = None
        self.upper_energy = None
        self.accepted_diabatic = None  # (E_S, E_T, V_soc, G_CDS) at accepted geometry

    # --- I/O: a single SOC job per evaluation -----------------------------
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

        with open(output, errors="replace") as handle:
            cds = _CDS_PATTERN.findall(handle.read())
        self.cds_energy = float(cds[0]) / Hartree_to_kcal if cds else 0.0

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
        diabatic_gradient_1 = np.asarray(lower.force_e1, dtype=float) / prefactor_1
        diabatic_gradient_2 = np.asarray(lower.force_e2, dtype=float) / prefactor_2
        upper_gradient = -lower_gradient + diabatic_gradient_1 + diabatic_gradient_2

        # Gradient blocks are parsed as (3, N); the optimizer wants (N, 3).
        lower.force = lower_gradient.T
        upper = qchem_out_force()
        upper.force = upper_gradient.T

        shift = self.cds_energy if self.add_cds_to_energies else 0.0
        lower.ene = float(soc.final_adiabatic_ene) + shift
        upper.ene = lower.ene + gap
        lower.final_adiabatic_ene = lower.ene
        lower.final_soc_ene = gap
        lower.final_vsoc_ene = soc.final_vsoc_ene
        lower._e1 = float(soc._e1) + shift
        lower._e2 = float(soc._e2) + shift
        self.diabatic_gradient_1 = diabatic_gradient_1.T
        self.diabatic_gradient_2 = diabatic_gradient_2.T

        self.state_1.out = lower
        self.state_2.out = upper
        self.state_1.ene_list.append(lower.ene)
        self.state_2.ene_list.append(upper.ene)
        self.state_1.gradient_list.append(lower.force)
        self.state_2.gradient_list.append(upper.force)
        self.lower_energy = lower.ene
        self.upper_energy = upper.ene
        self.diabatic_energy_1 = lower._e1
        self.diabatic_energy_2 = lower._e2
        self.soc_coupling = float(soc.final_vsoc_ene)

    def process_current_evaluation(self):
        accepted = super().process_current_evaluation()
        if accepted:
            self.accepted_diabatic = (
                self.diabatic_energy_1,
                self.diabatic_energy_2,
                self.soc_coupling,
                self.cds_energy,
            )
        return accepted

    # --- diagnostics -------------------------------------------------------
    def summary(self):
        return (
            f"E-={self.lower_energy:.10f} Ha; E+={self.upper_energy:.10f} Ha; "
            f"gap={(self.upper_energy - self.lower_energy) * Hartree_to_kcal:.5f} kcal/mol; "
            f"E_S={self.diabatic_energy_1:.10f}; E_T={self.diabatic_energy_2:.10f}; "
            f"V_soc={self.soc_coupling:.6e} Ha; G_CDS={self.cds_energy * Hartree_to_kcal:.4f} kcal/mol"
        )
