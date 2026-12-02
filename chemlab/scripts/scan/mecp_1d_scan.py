
import os
import numpy as np
from subprocess import Popen
from chemlab.util.mecp import constrained_mecp, mecp_soc
from chemlab.util.constrained_soc import constrained_soc
from chemlab.util.constrained_sacp import constrained_sacp
from chemlab.util.constrained_sa_min import constrained_sa_min
from chemlab.util.file_system import qchem_file
import matplotlib.pyplot as plt

QCHEM_ENV_SETUP = """
export QC=${QC:-/scratch/moriya/software/soc}
export QCAUX=${QCAUX:-/home/chance/software/qcaux}
source "$QC/bin/qchem.setup.sh"
"""


def check_qchem_success(output_file):
    if not os.path.exists(output_file):
        return False
    with open(output_file) as f:
        return "Thank you very much for using Q-Chem" in f.read()


def plot_mecp_scan_progress(dist_list, energy1_list, energy2_list,scan_dir):
    plt.figure(figsize=(6, 4))
    plt.plot(
        dist_list,
        energy1_list,
        marker="o",
        linestyle="-",
        color="blue",
        label="State 1",
    )
    plt.plot(
        dist_list,
        energy2_list,
        marker="s",
        linestyle="--",
        color="red",
        label="State 2",
    )
    plt.xlabel("Restrained Distance (Å)")
    plt.ylabel("State Energy (Hartree)")
    plt.title("Constrained MECP Scan")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{scan_dir}/mecp_scan_progress.png")
    plt.close()


def plot_opt_step_progress(energy1_list, energy2_list, gap_list, step_list, dist,scan_dir):
    fig, axs = plt.subplots(2, 1, figsize=(7, 6), sharex=True)

    axs[0].plot(step_list, energy1_list, label="State 1 Energy", marker='o')
    axs[0].plot(step_list, energy2_list, label="State 2 Energy", marker='x')
    axs[0].set_ylabel("Energy (Hartree)")
    axs[0].legend()
    axs[0].grid(True)
    axs[0].set_title(f"Optimization Trajectory at Restrained Distance {dist:.3f} Å")

    axs[1].plot(step_list, gap_list, label="|E1 - E2|", color="purple", marker='s')
    axs[1].set_xlabel("Optimization Step")
    axs[1].set_ylabel("Energy Gap (Hartree)")
    axs[1].legend()
    axs[1].grid(True)

    plt.tight_layout()
    plt.savefig(f"{scan_dir}/opt_step_progress_{dist:.3f}.png")
    plt.close()


from chemlab.scripts.base import QchemBaseScript
from chemlab.config.config_loader import ConfigBase
class MECP1DScanConfig(ConfigBase):
    section_name = "mecp_1d_scan"

class MECP1DScan(QchemBaseScript):
    name = "mecp_1d_scan"
    config = MECP1DScanConfig
    def run(self,cfg):
        ref_template = cfg.ref
        scan_dir =cfg.out_path
        atom1 = cfg.atom1
        atom2 = cfg.atom2
        dist_range = cfg.dist_range
        atom3 = getattr(cfg, "atom3", 0)
        atom4 = getattr(cfg, "atom4", 0)
        dist_range2 = getattr(cfg, "dist_range2", [])
        use_second_constraint = bool(atom3 and atom4 and dist_range2)
        prefix= cfg.prefix
        spin1=cfg.spin1
        spin2=cfg.spin2
        method = cfg.method
        stepsize=cfg.max_stepsize
        converge_limit=cfg.converge_limit
        K=cfg.restrain_const
        ncore = cfg.ncore
        max_opt_steps=cfg.max_opt_steps
        os.makedirs(scan_dir, exist_ok=True)
        if use_second_constraint and len(dist_range2) != len(dist_range):
            raise ValueError("dist_range2 must have the same length as dist_range")
        energy1_list = []
        energy2_list = []
        dist_list = []
        dist2_list = []
        soc_ene_list = []
        diabatic_records = []
        convergence_list = []
        stalled_list = []
        for i, dist in enumerate(dist_range):
            print(f"\n Step {i}: Restrain bond {atom1}-{atom2} to {dist:.3f} Å")
            if use_second_constraint:
                print(
                    f"         Restrain bond {atom3}-{atom4} "
                    f"to {dist_range2[i]:.3f} Å"
                )

            inp = qchem_file()
            inp.molecule.check = True
            inp.read_file(ref_template if i == 0 else os.path.join(scan_dir, f"{prefix}_step{i - 1}_final.inp"))
            ref_filename = f"{prefix}_step{i}.inp"
            ref_path = os.path.join(scan_dir, ref_filename)
            inp.generate_inp(ref_path)
            if method == "soc":
                test_mecp = mecp_soc()
                test_mecp.different_type = "soc"
                scan_list = [test_mecp.state_1]
            elif method == "mecp":
                test_mecp = constrained_mecp()
                test_mecp.different_type = cfg.gradient
                scan_list = [test_mecp.state_1, test_mecp.state_2]
            elif method == "soc_max":
                # constrained minimization of the upper spin-adiabatic state
                test_mecp = constrained_soc()
                scan_list = [test_mecp.state_1]
            elif method == "sacp":
                # Appendix-D SACP search (min Delta_soc, seam E-) under exact constraints
                test_mecp = constrained_sacp()
                scan_list = [test_mecp.state_1]
            elif method == "sa_min":
                # constrained minimization of the lower spin-adiabatic state E-
                test_mecp = constrained_sa_min()
                scan_list = [test_mecp.state_1]
            else:
                raise ValueError(f"Unsupported scan method: {method}")

            test_mecp.ref_path = scan_dir
            test_mecp.ref_filename = ref_filename
            test_mecp.out_path = scan_dir
            test_mecp.prefix = f"{prefix}_step{i}_"
            test_mecp.state_1.spin = spin1
            test_mecp.state_2.spin = spin2
            test_mecp.stepsize = stepsize
            test_mecp.max_stepsize = stepsize
            test_mecp.converge_limit = converge_limit
            if method in ("mecp", "soc_max", "sacp", "sa_min"):
                test_mecp.set_distance_constraint(atom1 - 1, atom2 - 1, dist)
                if use_second_constraint:
                    test_mecp.add_distance_constraint(
                        atom3 - 1, atom4 - 1, dist_range2[i]
                    )
            test_mecp.read_init_structure()
            test_mecp.generate_new_inp()

            converged = False
            for step in range(max_opt_steps):
                print(f"\n>>> Constrained-MECP optimization step {step}")
                test_mecp.job_num = step
                test_mecp.generate_new_inp()

                processes = []
                out_files = []
                for state in scan_list:
                    inpfile = os.path.join(test_mecp.out_path, state.job_name)
                    outfile = inpfile.replace(".inp", ".out")
                    out_files.append(outfile)
                    cmd = f"""{QCHEM_ENV_SETUP}qchem -nt {ncore if len(scan_list) == 1 else ncore//2} {inpfile} {outfile}"""
                    processes.append(Popen(cmd, shell=True, executable="/bin/bash"))

                return_codes = [process.wait() for process in processes]
                if any(code != 0 for code in return_codes) or not all(
                    check_qchem_success(path) for path in out_files
                ):
                    raise RuntimeError(
                        f"Q-Chem failed at scan point {i}, optimization step {step}"
                    )

                test_mecp.read_output()
                test_mecp.calc_new_gradient()

                if method in ("mecp", "soc_max", "sacp", "sa_min"):
                    if method in ("soc_max", "sacp", "sa_min"):
                        print("SA-UKS evaluation: " + test_mecp.summary())
                    accepted = test_mecp.process_current_evaluation()
                    if accepted and test_mecp.check_convergence():
                        converged = True
                        print(f"✅ Converged at scan step {i}")
                        break
                    if (not accepted and test_mecp.trust_radius is not None
                            and test_mecp.trust_radius <= 2.0 * test_mecp.min_trust_radius):
                        print(f"⚠️ Trust radius collapsed at scan step {i}; stopping at the best accepted point")
                        break

                    if accepted:
                        energies_1 = test_mecp.accepted_energy_1_list
                        energies_2 = test_mecp.accepted_energy_2_list
                        plot_opt_step_progress(
                            energies_1,
                            energies_2,
                            [
                                abs(e1 - e2)
                                for e1, e2 in zip(energies_1, energies_2)
                            ],
                            list(range(len(energies_1))),
                            dist,
                            scan_dir,
                        )
                else:
                    test_mecp.restrain_ene(
                        atom1 - 1, atom2 - 1, dist, K=K
                    )
                    test_mecp.restrain_force(
                        atom1 - 1, atom2 - 1, dist, K=K
                    )
                    test_mecp.parallel_gradient += test_mecp.F_EI
                    if test_mecp.check_convergence():
                        converged = True
                        print(f"✅ Converged at scan step {i}")
                        break

                if step + 1 < max_opt_steps:
                    test_mecp.update_structure()

            if not converged:
                print(
                    f"⚠️ Scan step {i} did not converge in "
                    f"{max_opt_steps} evaluations"
                )

            if method in ("mecp", "soc_max", "sacp", "sa_min"):
                test_mecp.restore_accepted_structure()
                E1 = test_mecp.accepted_energy_1
                E2 = test_mecp.accepted_energy_2
            else:
                E1 = test_mecp.state_1.out.ene
                E2 = test_mecp.state_2.out.ene

            final_name = os.path.join(
                scan_dir, f"{prefix}_step{i}_final.inp"
            )
            with open(final_name, "w") as fout:
                fout.write(
                    test_mecp.state_1.inp.molecule.return_output_format()
                )
                fout.write(test_mecp.state_1.inp.remain_texts)

            energy1_list.append(E1)
            energy2_list.append(E2)
            convergence_list.append(converged)
            if method == "soc":
                soc = test_mecp.state_1.out.final_vsoc_ene
                soc_ene_list.append(soc)
                np.save(f"{scan_dir}/gap.npy", soc_ene_list)
            if method in ("soc_max", "sacp", "sa_min"):
                es, et, vsoc, cds = test_mecp.accepted_diabatic
                diabatic_records.append((es, et, vsoc, cds))
                arr = np.asarray(diabatic_records, dtype=float)
                np.save(f"{scan_dir}/ES.npy", arr[:, 0])
                np.save(f"{scan_dir}/ET.npy", arr[:, 1])
                np.save(f"{scan_dir}/vsoc.npy", arr[:, 2])
                np.save(f"{scan_dir}/gcds.npy", arr[:, 3])
                if method == "sacp":
                    stalled_list.append(bool(getattr(test_mecp, "stalled", False)))
                    np.save(f"{scan_dir}/stalled.npy", np.asarray(stalled_list, dtype=bool))
            dist_list.append(dist)
            if use_second_constraint:
                dist2_list.append(dist_range2[i])
            plot_mecp_scan_progress(
                dist_list, energy1_list, energy2_list, scan_dir
            )
            np.save(f"{scan_dir}/E1.npy", energy1_list)
            np.save(f"{scan_dir}/E2.npy", energy2_list)
            np.save(f"{scan_dir}/dist.npy", dist_list)
            if use_second_constraint:
                np.save(f"{scan_dir}/dist2.npy", dist2_list)
            np.save(
                f"{scan_dir}/converged.npy",
                np.asarray(convergence_list, dtype=bool),
            )

        print("Constrained scan completed.")
        return dist_list

