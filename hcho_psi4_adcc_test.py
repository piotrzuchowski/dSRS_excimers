#!/usr/bin/env python3

import numpy as np
import psi4
import adcc


def main():
    psi4.set_memory("8 GB")
    psi4.core.set_num_threads(4)
    psi4.core.set_output_file("hcho_psi4_adcc_test.out", False)

    dimer = psi4.geometry(
        """
        units bohr
        H     -2.952697    -1.765898     2.266789
        H     -2.952697     1.765898     2.266789
        C     -2.952697     0.000000     1.155125
        O     -2.952697     0.000000    -1.152428
        --
        H      2.952697     1.765898     2.266789
        H      2.952697    -1.765898     2.266789
        C      2.952697     0.000000     1.155125
        O      2.952697     0.000000    -1.152428
        symmetry c1
        """
    )

    psi4.set_options(
        {
            "basis": "aug-cc-pVDZ",
            "reference": "rhf",
            "scf_type": "df",
            "e_convergence": 1e-10,
            "d_convergence": 1e-10,
        }
    )

    scf_e, wfn = psi4.energy("scf", molecule=dimer, return_wfn=True)
    print(f"SCF energy = {scf_e:.12f} Eh")

    state = adcc.adc2(wfn, n_singlets=3)
    energies = np.array(state.excitation_energy)

    print("\nADC(2) singlet excitation energies (Eh):")
    for i, e in enumerate(energies, start=1):
        print(f"  state {i}: {e:.12f}")

    delta_21 = energies[1] - energies[0]
    print(f"\nstate 2 - state 1 = {delta_21:.12f} Eh")
    print(f"state 2 - state 1 = {delta_21 * 27.211386245988:.12f} eV")


if __name__ == "__main__":
    main()
