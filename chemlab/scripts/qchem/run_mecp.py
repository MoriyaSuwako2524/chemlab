#!/usr/bin/env python3
"""Run the trust-region MECP optimizer."""

import csv
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from chemlab.config.config_loader import ConfigBase, QchemEnvConfig
from chemlab.scripts.base import Script
from chemlab.util.file_system import Hartree_to_kcal
from chemlab.util.robust_mecp import robust_mecp
from chemlab.util.robust_mecp_soc import robust_mecp_soc


class RunMecpTrustConfig(ConfigBase):
    # Reuse the established run_mecp command-line/configuration fields.
    section_name = "run_mecp"


class RunMecpTrust(Script):
    name = "run_mecp"
    config = RunMecpTrustConfig

    @staticmethod
    def _qchem_succeeded(output_file):
        if not os.path.exists(output_file):
            return False
        with open(output_file, errors="replace") as handle:
            return "Thank you very much for using Q-Chem" in handle.read()

    @staticmethod
    def _save_progress(out_path, optimizer, records):
        table = os.path.join(out_path, "mecp_diagnostics.tsv")
        fields = [
            "evaluation",
            "accepted",
            "energy_1_hartree",
            "energy_2_hartree",
            "average_energy_hartree",
            "gap_hartree",
            "gap_kcal_mol",
            "tangent_gradient_norm_hartree_per_angstrom",
            "merit_hartree",
            "trust_radius_angstrom",
        ]
        with open(table, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(records)

        accepted = [row for row in records if row["accepted"]]
        if not accepted:
            return
        ref = accepted[0]["average_energy_hartree"]
        x = [row["evaluation"] for row in accepted]
        average = [
            (row["average_energy_hartree"] - ref) * Hartree_to_kcal
            for row in accepted
        ]
        gaps = [row["gap_kcal_mol"] for row in accepted]
        gradients = [
            row["tangent_gradient_norm_hartree_per_angstrom"]
            for row in accepted
        ]

        fig, axes = plt.subplots(3, 1, figsize=(7.5, 8.0), sharex=True)
        axes[0].plot(x, average, "o-", ms=3)
        axes[0].set_ylabel("Average energy rise\n(kcal mol$^{-1}$)")
        axes[1].semilogy(x, gaps, "o-", ms=3)
        axes[1].axhline(
            optimizer.energy_tol * Hartree_to_kcal,
            color="0.4",
            linestyle="--",
        )
        axes[1].set_ylabel("|E1-E2|\n(kcal mol$^{-1}$)")
        axes[2].semilogy(x, gradients, "o-", ms=3)
        axes[2].axhline(
            optimizer.grad_tol, color="0.4", linestyle="--"
        )
        axes[2].set_ylabel("Tangent gradient norm")
        axes[2].set_xlabel("Accepted MECP evaluation")
        for axis in axes:
            axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(
            os.path.join(out_path, "mecp_trust_progress.png"),
            dpi=180,
        )
        plt.close(fig)

    def run(self, cfg):
        qchem_environment = QchemEnvConfig().env_script.strip()
        if not qchem_environment:
            raise ValueError("[run_mecp] No Q-Chem environment configured")
        if cfg.jobtype not in ("mecp", "mecp_soc"):
            raise ValueError("run_mecp supports jobtype=mecp or mecp_soc")

        optimizer = (
            robust_mecp_soc() if cfg.jobtype == "mecp_soc" else robust_mecp()
        )
        gradient_type = cfg.gradient
        with open(cfg.path, errors="replace") as reference_handle:
            reference_text = reference_handle.read().upper()
        if (
            gradient_type == "analytical"
            and "SOLVENT_METHOD" in reference_text
            and ("SMD" in reference_text or "PCM" in reference_text)
        ):
            gradient_type = "smd"
        optimizer.different_type = (
            "soc" if cfg.jobtype == "mecp_soc" else gradient_type
        )
        optimizer.ref_path = os.path.dirname(cfg.path)
        optimizer.ref_filename = os.path.basename(cfg.file)
        optimizer.out_path = os.path.dirname(cfg.out)
        optimizer.state_1.spin = cfg.spin1
        optimizer.state_2.spin = cfg.spin2
        optimizer.max_stepsize = cfg.max_stepsize
        optimizer.step_size = cfg.step_size
        optimizer.converge_limit = cfg.conv
        os.makedirs(optimizer.out_path, exist_ok=True)

        log_path = os.path.join(optimizer.out_path, "mecp.log")
        records = []
        converged = False
        optimizer.read_init_structure()

        with open(log_path, "w", buffering=1) as log:
            log.write("Trust-region MECP optimization\n")
            log.write(f"Reference: {cfg.path}\n")
            log.write(f"Gradient parser: {optimizer.different_type}\n")
            log.write(
                f"Thresholds: gap={optimizer.energy_tol:.5e} Ha, "
                f"gradient={optimizer.grad_tol:.5e} Ha/Angstrom, "
                f"displacement={optimizer.disp_tol:.5e} Angstrom\n"
            )

            for step in range(cfg.max_steps):
                print(f"\n>>> Trust-region MECP evaluation {step}")
                log.write(f"\n>>> Trust-region MECP evaluation {step}\n")
                optimizer.job_num = step
                optimizer.generate_new_inp()

                processes = []
                output_files = []
                states = (
                    (optimizer.state_1,)
                    if cfg.jobtype == "mecp_soc"
                    else (optimizer.state_1, optimizer.state_2)
                )
                threads_per_job = (
                    cfg.nthreads
                    if cfg.jobtype == "mecp_soc"
                    else cfg.nthreads // 2
                )
                for state in states:
                    input_file = os.path.join(
                        optimizer.out_path, state.job_name
                    )
                    output_file = input_file[:-4] + ".out"
                    output_files.append(output_file)
                    command = (
                        f"{qchem_environment}\n"
                        f"qchem -nt {threads_per_job} "
                        f"{input_file} {output_file}\n"
                    )
                    processes.append(
                        subprocess.Popen(
                            command,
                            shell=True,
                            executable="/bin/bash",
                        )
                    )

                return_codes = [process.wait() for process in processes]
                if any(code != 0 for code in return_codes) or not all(
                    self._qchem_succeeded(path) for path in output_files
                ):
                    raise RuntimeError(
                        f"Q-Chem failed during MECP evaluation {step}"
                    )

                optimizer.read_output()
                optimizer.calc_new_gradient()
                accepted = optimizer.process_current_evaluation()

                record = {
                    "evaluation": step,
                    "accepted": accepted,
                    "energy_1_hartree": optimizer.state_1.out.ene,
                    "energy_2_hartree": optimizer.state_2.out.ene,
                    "average_energy_hartree": optimizer.average_energy,
                    "gap_hartree": abs(optimizer.energy_gap),
                    "gap_kcal_mol": abs(optimizer.energy_gap)
                    * Hartree_to_kcal,
                    "tangent_gradient_norm_hartree_per_angstrom": float(
                        (optimizer.tangent_gradient ** 2).sum() ** 0.5
                    ),
                    "merit_hartree": optimizer.merit_value,
                    "trust_radius_angstrom": optimizer.trust_radius,
                }
                records.append(record)
                self._save_progress(optimizer.out_path, optimizer, records)
                log.write(
                    f"accepted={accepted}; "
                    f"average={optimizer.average_energy:.10f} Ha; "
                    f"gap={abs(optimizer.energy_gap):.5e} Ha; "
                    f"tangent_gradient={record['tangent_gradient_norm_hartree_per_angstrom']:.5e} Ha/Angstrom; "
                    f"merit={optimizer.merit_value:.10f} Ha; "
                    f"trust={optimizer.trust_radius:.5e} Angstrom\n"
                )

                if accepted and optimizer.check_convergence():
                    converged = True
                    print(f"\n>>> Converged at evaluation {step}")
                    log.write(f"Converged at evaluation {step}\n")
                    break

                if step + 1 < cfg.max_steps:
                    optimizer.update_structure()

            optimizer.restore_accepted_structure()
            final_name = os.path.join(
                optimizer.out_path, f"{optimizer.prefix}_final.inp"
            )
            with open(final_name, "w") as final:
                final.write(
                    optimizer.state_1.inp.molecule.return_output_format()
                )
                final.write(optimizer.state_1.inp.remain_texts)

            final_gap = abs(
                optimizer.accepted_energy_1 - optimizer.accepted_energy_2
            )
            final_gradient = float(
                (optimizer.accepted_tangent_gradient ** 2).sum() ** 0.5
            )
            log.write(f"Final accepted structure: {final_name}\n")
            log.write(f"Converged: {converged}\n")
            log.write(
                f"Final accepted energies: {optimizer.accepted_energy_1:.10f}, "
                f"{optimizer.accepted_energy_2:.10f} Ha\n"
            )
            log.write(f"Final accepted gap: {final_gap:.5e} Ha\n")
            log.write(
                f"Final tangent gradient norm: {final_gradient:.5e} Ha/Angstrom\n"
            )
            log.write(f"Rejected trials: {optimizer.rejected_steps}\n")

        print(
            "Trust-region MECP optimization finished: "
            f"converged={converged}"
        )
