#!/usr/bin/env python3
"""
Non-DF SAPT(CIS) utilities built on helper_SAPT.

Initial scope:
- build the CIS/TDA singlet A matrix for monomer A or B
- diagonalize it to obtain the full excitation spectrum
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import psi4

from .helper_SAPT import helper_SAPT


BASIS_PRIMARY = "aug-cc-pVDZ"
SCRATCH_DIR = "psi4_scratch"

WATER_DIMER_GEOM = """
units angstrom
O   -0.066999140   0.000000000   1.494354740
H    0.815734270   0.000000000   1.865866390
H    0.068855100   0.000000000   0.539142770
--
O    0.062547750   0.000000000  -1.422632080
H   -0.406965400  -0.760178410  -1.771744500
H   -0.406965400   0.760178410  -1.771744500
symmetry c1
"""


@dataclass
class CISResult:
    monomer: str
    matrix: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    excitation_energies: np.ndarray


def setup_psi4():
    psi4.set_memory("8 GB")
    psi4.core.set_num_threads(4)
    psi4.core.set_output_file("sapt_cis_dispersion.out", False)
    psi4.set_options(
        {
            "basis": BASIS_PRIMARY,
            "scf_type": "pk",
            "reference": "rhf",
            "e_convergence": 1e-8,
            "d_convergence": 1e-8,
        }
    )
    psi4.core.IOManager.shared_object().set_default_path(SCRATCH_DIR)


def build_dimer():
    mol = psi4.geometry(WATER_DIMER_GEOM)
    mol.reset_point_group("c1")
    mol.update_geometry()
    return mol


def _cis_terms(sapt: helper_SAPT, monomer: str):
    monomer = monomer.upper()
    if monomer == "A":
        no = sapt.ndocc_A
        nv = sapt.nvirt_A
        eps_ov = sapt.eps("a", dim=2) - sapt.eps("r")
        voov = sapt.v("raar")
        v_ovov = sapt.v("rara")
        rhf_e = sapt.rhfA
    elif monomer == "B":
        no = sapt.ndocc_B
        nv = sapt.nvirt_B
        eps_ov = sapt.eps("b", dim=2) - sapt.eps("s")
        voov = sapt.v("sbbs")
        v_ovov = sapt.v("sbsb")
        rhf_e = sapt.rhfB
    else:
        raise ValueError("monomer must be 'A' or 'B'.")
    return no, nv, eps_ov, voov, v_ovov, rhf_e


def build_cis_matrix(sapt: helper_SAPT, monomer: str = "A") -> np.ndarray:
    """Build the singlet CIS/TDA A matrix in the occupied-virtual basis."""
    no, nv, eps_ov, voov, v_ovov, _ = _cis_terms(sapt, monomer)

    # Match the singlet orbital Hessian structure used in helper_SAPT.chf.
    direct = 2.0 * voov - v_ovov.swapaxes(2, 3)
    exchange_like = voov.swapaxes(1, 3)
    exchange_like = 2.0 * exchange_like - exchange_like.swapaxes(2, 3)
    a_ovOV = np.einsum("vOoV->ovOV", direct + exchange_like.swapaxes(1, 3))

    nov = no * nv
    a_mat = a_ovOV.reshape(nov, nov).copy(order="C")
    a_mat[np.diag_indices_from(a_mat)] -= eps_ov.ravel()
    a_mat = 0.5 * (a_mat + a_mat.T)
    return a_mat


def diagonalize_cis_matrix(sapt: helper_SAPT, monomer: str = "A") -> CISResult:
    a_mat = build_cis_matrix(sapt, monomer=monomer)
    evals, evecs = np.linalg.eigh(a_mat)
    return CISResult(
        monomer=monomer.upper(),
        matrix=a_mat,
        eigenvalues=evals,
        eigenvectors=evecs,
        excitation_energies=evals,
    )


def state_projector(result: CISResult, state_index: int) -> np.ndarray:
    """Projector Q_n = I - X_n X_n^T onto the subspace orthogonal to state n."""
    x_n = result.eigenvectors[:, state_index].real
    ident = np.eye(result.matrix.shape[0])
    return ident - np.outer(x_n, x_n)


def projected_shifted_matrix(result: CISResult, state_index: int) -> np.ndarray:
    """Atilde_n = Q_n (A - Omega_n I) Q_n for state n."""
    omega_n = result.excitation_energies[state_index]
    ident = np.eye(result.matrix.shape[0])
    q_n = state_projector(result, state_index)
    shifted = result.matrix - omega_n * ident
    return q_n @ shifted @ q_n


def print_cis_spectrum(result: CISResult, nroot: int | None = 10):
    print(f"\nMonomer {result.monomer} CIS/TDA spectrum")
    print("-" * 70)
    print(f"{'Root':>4s} {'Excitation (Eh)':>20s} {'Excitation (eV)':>20s}")
    ev = 27.211386245988
    energies = result.excitation_energies
    limit = len(energies) if nroot is None else min(nroot, len(energies))
    for i in range(limit):
        print(f"{i + 1:4d} {energies[i]:20.10f} {energies[i] * ev:20.10f}")


def main():
    setup_psi4()
    dimer = build_dimer()
    sapt = helper_SAPT(dimer, memory=8, reference="RHF")
    result = diagonalize_cis_matrix(sapt, monomer="A")
    print_cis_spectrum(result, nroot=20)
    q_1 = state_projector(result, 0)
    a_tilde_1 = projected_shifted_matrix(result, 0)
    print("\nProjected CIS Matrix Diagnostics")
    print("-" * 70)
    print(f"Q_1 shape        = {q_1.shape}")
    print(f"Atilde_1 shape   = {a_tilde_1.shape}")
    print(f"||Q_1 X_1||      = {np.linalg.norm(q_1 @ result.eigenvectors[:, 0]):.6e}")
    print(f"trace(Q_1)       = {np.trace(q_1):.6f}")


if __name__ == "__main__":
    main()
