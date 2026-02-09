#!/usr/bin/env python3
"""Degenerate SAPT (S2) CIS-coupling prototype.

This is a corrected version of `sapt_degenerate.py` with consistent use of
matrix-element routines from `theory_combined.py`.

Key convention:
  - functions named `*_v_p2_*` in theory_combined return 
        <... | V (1 + P2) | ...>
    for OFF-diagonal (A<->B) blocks,
    i.e. they already INCLUDE the direct <...|V|...> term.
  - diagonal `*_v_p2_*` return only <...| V P2 | ...> and must be added to
    the separate <...|V|...> diagonal contribution.

Hence, off-diagonal H_AB/H_BA must be built from *_v_p2_* alone (or,
equivalently, add V and (VP2-only) where VP2-only is defined as
`*_v_p2_* - *_v_*`).
"""

import numpy as np
import psi4

from helper_SAPT import helper_SAPT, sapt_printer, sapt_timer
from theory_combined import (
    TheoryDiagInputs,
    TheoryInputs,
    compute_ca_p2_cb,
    compute_ca_p2_ca,
    compute_ca_v_cb,
    compute_cb_v_ca,
    compute_ca_v_ca,
    compute_cb_p2_ca,
    compute_ca_v_p2_cb,
    compute_cb_v_p2_ca,
    compute_ca_v_p2_ca,
    compute_cb_p2_cb,
    compute_cb_v_cb,
    compute_cb_v_p2_cb,
)


np.set_printoptions(precision=5, linewidth=200, threshold=2000, suppress=True)


DIMER_GEOM_7 = """
units bohr
O    0.00000000   0.00000000   0.00000000
H    1.80800000   0.00000000   0.00000000
H   -0.46410000   0.00000000  -1.74830000
--
O    7.00000000   0.00000000   0.00000000
H    7.95510000  -0.55140000   1.43380000
H    7.95510000  -0.55140000  -1.43380000
symmetry c1
"""


DIMER_GEOM_12 = """
units bohr
O    0.00000000   0.00000000   0.00000000
H    1.80800000   0.00000000   0.00000000
H   -0.46410000   0.00000000  -1.74830000
--
O   12.00000000   0.00000000   0.00000000
H   12.95510000  -0.55140000   1.43380000
H   12.95510000  -0.55140000  -1.43380000
symmetry c1
"""


WATER_DIMER_GEOM = """
O   -0.066999140   0.000000000   1.494354740
H    0.815734270   0.000000000   1.865866390
H    0.068855100   0.000000000   0.539142770
--
O    0.062547750   0.000000000  -1.422632080
H   -0.406965400  -0.760178410  -1.771744500
H   -0.406965400   0.760178410  -1.771744500
symmetry c1
"""


PARALLEL_DIMER_GEOM_X = """
units bohr
O    0.00000000   0.00000000   0.00000000
H    1.80800000   0.00000000   0.00000000
H   -0.46410000   0.00000000  -1.74830000
--
O    0.00000000  7.00000000   0.00000000
H    1.80800000  7.00000000   0.00000000
H   -0.46410000  7.00000000  -1.74830000
symmetry c1
"""

ACETONE_DIMER_GEOM = """
units angstrom
C 1.405018 0.000205 0.166135
O 1.967322 0.000021 1.322501
C 1.506550 -1.293184 -0.619251
H 2.508365 -1.412169 -1.046902
H 1.299011 -2.146770 0.022916
H 0.769559 -1.249774 -1.420412
C 1.504733 1.294623 -0.617844
H 2.506131 1.415066 -1.046047
H 0.767301 1.251235 -1.418604
H 1.296764 2.147331 0.025379
--
C -1.570696 -0.000577 -0.159152
O -1.459552 -0.001474 -1.362666
C -1.672024 1.280714 0.630596
H -0.941988 1.278940 1.440594
H -1.511307 2.133583 -0.023053
H -2.664125 1.349775 1.081819
C -1.670296 -1.280745 0.632661
H -1.505571 -2.134240 -0.019189
H -0.942558 -1.275732 1.444716
H -2.663460 -1.351839 1.081231
symmetry c1
"""
#  minimum and minimum + 1.0 displacement along Z  
HCHO_DIMER_GEOM = """
C          0.00000000       0.60123980      -1.35383976
O          0.00000000      -0.59301814      -1.55209021
H          0.93542250       1.17427624      -1.26515132
H         -0.93542250       1.17427624      -1.26515132
--
0 1
C          0.00000000      -0.60200476       1.55228866
O          0.00000000       0.59238638       1.35511328
H          0.00000000      -1.00937982       2.57524635
H          0.00000000      -1.32002906       0.71694997
units angstrom
symmetry c1
"""
HCHO_DIMER_GEOM_plus1="""
C          0.00000000       0.60123980      -1.35383976
O          0.00000000      -0.59301814      -1.55209021
H          0.93542250       1.17427624      -1.26515132
H         -0.93542250       1.17427624      -1.26515132
--
0 1
C          0.00000000      -0.60200476       2.55228866
O          0.00000000       0.59238638       2.35511328
H          0.00000000      -1.00937982       3.57524635
H          0.00000000      -1.32002906       1.71694997
units angstrom
symmetry c1
"""


def setup_psi4():
    psi4.set_memory("1 GB")
    psi4.core.set_output_file("output.dat", False)
    psi4.set_options(
        {
            "basis": "cc-pVDZ",
            "e_convergence": 1e-8,
            "d_convergence": 1e-8,
            "reference": "rhf",
        }
    )


def build_dimer(geom=None):
    # mol = psi4.geometry(geom or WATER_DIMER_GEOM)
    mol = psi4.geometry(HCHO_DIMER_GEOM_plus1)
    mol.reset_point_group("c1")
    mol.update_geometry()
    return mol


def _to_numpy(obj):
    if hasattr(obj, "to_array"):
        return obj.to_array()
    return np.asarray(obj)


def find_td_evec_key(wfn, root=1, lr="RIGHT", spin="ALPHA"):
    lr = lr.upper()
    spin = spin.upper()
    keys = list(wfn.variables().keys())
    cand = [
        k
        for k in keys
        if "TD-" in k.upper()
        and "EIGENVECTOR" in k.upper()
        and f"ROOT 0 -> ROOT {root}" in k.upper()
        and lr in k.upper()
        and spin in k.upper()
    ]
    if not cand:
        raise KeyError("Could not locate TD eigenvector for requested root.")
    return cand[0]


def find_td_energy_key(wfn, root=1):
    keys = list(wfn.variables().keys())
    cand = [k for k in keys if "EXCITATION ENERGY" in k.upper() and f"ROOT 0 -> ROOT {root}" in k.upper()]
    if not cand:
        raise KeyError("Could not locate TD excitation energy for requested root.")
    for k in cand:
        if "TRANSITION" not in k.upper():
            return k
    return cand[0]


def get_td_excitation_energy(wfn, root=1):
    key = find_td_energy_key(wfn, root=root)
    return key, float(wfn.variable(key))


def get_cis_amplitudes_from_tda(wfn, root=1, spin="ALPHA"):
    key = find_td_evec_key(wfn, root=root, lr="RIGHT", spin=spin)
    x_vec = _to_numpy(wfn.variable(key))
    if x_vec.ndim == 1:
        nocc = wfn.nalpha()
        nmo = wfn.nmo()
        nvir = nmo - nocc
        x_vec = x_vec.reshape((nocc, nvir), order="C")
    return key, x_vec


def build_monomers(dimer):
    # DCBS monomers (fragment 1 with fragment 2 as ghosts, and vice versa).
    monomer_a = dimer.extract_subsets(1, 2)
    monomer_b = dimer.extract_subsets(2, 1)
    monomer_a.reset_point_group("c1")
    monomer_b.reset_point_group("c1")
    monomer_a.update_geometry()
    monomer_b.update_geometry()
    return monomer_a, monomer_b


def run_cis_for_monomer(monomer, nstates=5, root=1):
    psi4.set_options(
        {
            "tdscf_states": [nstates],
            "tdscf_tda": True,
            "tdscf_print": 1,
        }
    )
    _, wfn = psi4.energy("td-scf", return_wfn=True, molecule=monomer)
    _, x_vec = get_cis_amplitudes_from_tda(wfn, root=root, spin="ALPHA")
    return x_vec, wfn


def run_supermolecular_tda(dimer, nstates=2):
    psi4.set_options(
        {
            "tdscf_states": [nstates],
            "tdscf_tda": True,
            "tdscf_print": 1,
        }
    )
    _, wfn = psi4.energy("td-scf", return_wfn=True, molecule=dimer)
    energies = []
    keys = []
    for root in range(1, nstates + 1):
        key, e = get_td_excitation_energy(wfn, root=root)
        keys.append(key)
        energies.append(e)
    return keys, energies


def unit_cis_from_virtual(wfn, vir_index, occ_index=0):
    nocc = wfn.nalpha()
    nmo = wfn.nmo()
    nvir = nmo - nocc
    if vir_index < 0 or vir_index >= nvir:
        raise ValueError(f"vir_index {vir_index} out of range 0..{nvir-1}")
    if occ_index < 0 or occ_index >= nocc:
        raise ValueError(f"occ_index {occ_index} out of range 0..{nocc-1}")
    x = np.zeros((nocc, nvir))
    x[occ_index, vir_index] = 1.0
    return x


def build_cis_theory_inputs(sapt, c_A_ar, c_B_sb):
    return TheoryInputs(
        c_A_ar=c_A_ar,
        c_A_ra=c_A_ar.T,
        c_B_sb=c_B_sb,
        c_B_bs=c_B_sb.T,
        s_ba=sapt.s("ba"),
        s_rs=sapt.s("rs"),
        s_as=sapt.s("as"),
        s_rb=sapt.s("rb"),
        s_ab=sapt.s("ab"),
        s_sa=sapt.s("sa"),
        s_sr=sapt.s("sr"),
        s_br=sapt.s("br"),
        v_rbas=sapt.v("rbas"),
        v_abab=sapt.v("abab"),
        v_rbab=sapt.v("rbab"),
        v_abas=sapt.v("abas"),
        v_rbrb=sapt.v("rbrb"),
        v_rbrs=sapt.v("rbrs"),
        v_asab=sapt.v("asab"),
        v_asas=sapt.v("asas"),
        v_asrb=sapt.v("asrb"),
        v_asrs=sapt.v("asrs"),
        v_abrb=sapt.v("abrb"),
        vA_bb=sapt.potential("bb", "A"),
        vA_bs=sapt.potential("bs", "A"),
        vA_sb=sapt.potential("sb", "A"),
        vA_ss=sapt.potential("ss", "A"),
        vB_aa=sapt.potential("aa", "B"),
        vB_ra=sapt.potential("ra", "B"),
        vB_ar=sapt.potential("ar", "B"),
        vB_rr=sapt.potential("rr", "B"),
        V_0_=sapt.nuc_rep,
    )


def build_cis_diag_inputs(sapt, c_A_ar, c_B_sb):
    return TheoryDiagInputs(
        c_A_ar=c_A_ar,
        c_A_ra=c_A_ar.T,
        c_B_sb=c_B_sb,
        c_B_bs=c_B_sb.T,
        s_ab=sapt.s("ab"),
        s_ba=sapt.s("ba"),
        s_as=sapt.s("as"),
        s_sa=sapt.s("sa"),
        s_br=sapt.s("br"),
        s_rb=sapt.s("rb"),
        s_sr=sapt.s("sr"),
        s_rs=sapt.s("rs"),
        v_abab=sapt.v("abab"),
        v_abas=sapt.v("abas"),
        v_abrb=sapt.v("abrb"),
        v_abrs=sapt.v("abrs"),
        v_rbab=sapt.v("rbab"),
        v_rbas=sapt.v("rbas"),
        v_rbrb=sapt.v("rbrb"),
        v_rbrs=sapt.v("rbrs"),
        v_asab=sapt.v("asab"),
        v_asas=sapt.v("asas"),
        v_asrb=sapt.v("asrb"),
        v_asrs=sapt.v("asrs"),
        vA_bb=sapt.potential("bb", "A"),
        vA_bs=sapt.potential("bs", "A"),
        vA_sb=sapt.potential("sb", "A"),
        vA_ss=sapt.potential("ss", "A"),
        vB_aa=sapt.potential("aa", "B"),
        vB_ar=sapt.potential("ar", "B"),
        vB_ra=sapt.potential("ra", "B"),
        vB_rr=sapt.potential("rr", "B"),
        V_0_=sapt.nuc_rep,
    )


def solve_generalized_eigen_symm(h_mat, s_mat):
    """Solve symmetric generalized EVP: H x = e S x.

    Uses Cholesky on S when possible for real eigenvalues/vectors.
    """
    # Cholesky requires SPD.
    try:
        L = np.linalg.cholesky(s_mat)
        # A = L^{-1} H L^{-T}
        tmp = np.linalg.solve(L, h_mat)
        A = np.linalg.solve(L, tmp.T).T
        evals, y = np.linalg.eigh(A)
        x = np.linalg.solve(L.T, y)
        return evals, x
    except np.linalg.LinAlgError:
        # Fallback: general solve
        s_inv_h = np.linalg.solve(s_mat, h_mat)
        evals, evecs = np.linalg.eig(s_inv_h)
        return evals, evecs


def compute_ground_e1(sapt):
    # Electrostatics (Elst10)
    elst10 = 4 * np.einsum("abab", sapt.vt("abab"))

    # Exchange (Exch10, S^2)
    vt_abba = sapt.vt("abba")
    vt_abaa = sapt.vt("abaa")
    vt_abbb = sapt.vt("abbb")
    vt_abab = sapt.vt("abab")
    s_ab = sapt.s("ab")

    exch10 = np.einsum("abba", vt_abba)

    tmp = 2 * vt_abaa - vt_abaa.swapaxes(2, 3)
    exch10 += np.einsum("Ab,abaA", s_ab, tmp)

    tmp = 2 * vt_abbb - vt_abbb.swapaxes(2, 3)
    exch10 += np.einsum("Ba,abBb", s_ab.T, tmp)

    exch10 -= 2 * np.einsum("Ab,BA,abaB", s_ab, s_ab.T, vt_abab)
    exch10 -= 2 * np.einsum("AB,Ba,abAb", s_ab, s_ab.T, vt_abab)
    exch10 += np.einsum("Ab,Ba,abAB", s_ab, s_ab.T, vt_abab)

    exch10 *= -2

    return elst10, exch10


def main():
    setup_psi4()
    dimer = build_dimer()

    mon_a, mon_b = build_monomers(dimer)
    cis_root = 1
    use_unit_cis = False 
    unit_vir_index = 0 # 0-based within virtual block; HOMO -> default occ_index=0
    if use_unit_cis:
        _, wfn_a = psi4.energy("scf", return_wfn=True, molecule=mon_a)
        _, wfn_b = psi4.energy("scf", return_wfn=True, molecule=mon_b)
        x_a = unit_cis_from_virtual(wfn_a, unit_vir_index, occ_index=0)
        x_b = unit_cis_from_virtual(wfn_b, unit_vir_index, occ_index=0)
    else:
        x_a, wfn_a = run_cis_for_monomer(mon_a, nstates=5, root=cis_root)
        x_b, wfn_b = run_cis_for_monomer(mon_b, nstates=5, root=cis_root)

    # SAPT index conventions:
    #   c_A_ar: (occ_A, vir_A) already as x_a
    #   c_B_sb: (vir_B, occ_B) => transpose x_b from (occ_B, vir_B)
    c_A_ar = x_a
    c_B_sb = x_b.T

    # Normalize by 1/sqrt(2) as requested
    norm_factor = 1.0 / np.sqrt(2.0)
    c_A_ar *= norm_factor
    c_B_sb *= norm_factor

    # Quick sanity: Frobenius norms of CIS coefficient blocks
    # norm_cA = np.linalg.norm(c_A_ar)
    # norm_cB = np.linalg.norm(c_B_sb)
    # print("\nCIS coefficient norms (Frobenius):")
    # print(f"  ||c_A|| = {norm_cA:.8f}")
    # print(f"  ||c_B|| = {norm_cB:.8f}")

    sapt = helper_SAPT(dimer, memory=12)

    # Ground-state E1 (non-DF)
    elst10, exch10 = compute_ground_e1(sapt)
    print("\nGround-state E1 (non-DF)")
    print("-" * 70)
    sapt_printer("Elst10", elst10)
    sapt_printer("Exch10 (S^2)", exch10)
    sapt_printer("E1 total", elst10 + exch10)

    # Excitation energies (informational only).
    if not use_unit_cis:
        key_a, e_a = get_td_excitation_energy(wfn_a, root=cis_root)
        key_b, e_b = get_td_excitation_energy(wfn_b, root=cis_root)
        print("\nSelected CIS root excitation energies:")
        print(f"  A: {key_a} = {e_a:.10f} Eh")
        print(f"  B: {key_b} = {e_b:.10f} Eh")

    cis_inputs = build_cis_theory_inputs(sapt, c_A_ar, c_B_sb)
    diag_inputs = build_cis_diag_inputs(sapt, c_A_ar, c_B_sb)

    # Overlaps
    S_AA = 1.0 + compute_ca_p2_ca(diag_inputs)
    S_BB = 1.0 + compute_cb_p2_cb(diag_inputs)
    S_AB = compute_ca_p2_cb(cis_inputs)
    S_BA = compute_cb_p2_ca(cis_inputs)

    # Hamiltonian blocks
    V_AA = compute_ca_v_ca(diag_inputs)
    VP2_AA = compute_ca_v_p2_ca(diag_inputs)
    H_AA = V_AA + VP2_AA

    V_BB = compute_cb_v_cb(diag_inputs)
    VP2_BB = compute_cb_v_p2_cb(diag_inputs)
    H_BB = V_BB + VP2_BB

    # Off-diagonal: these theory_combined routines already include <V> + <V P2>
    H_AB = compute_ca_v_p2_cb(cis_inputs)
    H_BA = compute_cb_v_p2_ca(cis_inputs)

    # Diagnostics: extract VP2-only if needed
    V_AB = compute_ca_v_cb(cis_inputs)
    V_BA = compute_cb_v_ca(cis_inputs)
    VP2_AB = H_AB - V_AB
    VP2_BA = H_BA - V_BA

    print("\nCIS blocks (microhartree):")
    print(f"  V_AA        = {V_AA*1e6: .6f}")
    print(f"  VP2_AA      = {VP2_AA*1e6: .6f}")
    print(f"  V(1+P2)_AA  = {H_AA*1e6: .6f}")
    print(f"  V_BB        = {V_BB*1e6: .6f}")
    print(f"  VP2_BB      = {VP2_BB*1e6: .6f}")
    print(f"  V(1+P2)_BB  = {H_BB*1e6: .6f}")
    print(f"  V_AB        = {V_AB*1e6: .6f}")
    print(f"  VP2_AB      = {VP2_AB*1e6: .6f}")
    print(f"  V(1+P2)_AB  = {H_AB*1e6: .6f}")
    print(f"  V_BA        = {V_BA*1e6: .6f}")
    print(f"  VP2_BA      = {VP2_BA*1e6: .6f}")
    print(f"  V(1+P2)_BA  = {H_BA*1e6: .6f}")
    print(f"  S_AB=P2_AB  = {S_AB*1e6: .6f}")
    print(f"  S_BA=P2_BA  = {S_BA*1e6: .6f}")

    h_mat = np.array([[H_AA, H_AB], [H_BA, H_BB]], dtype=float)
    s_mat = np.array([[S_AA, S_AB], [S_BA, S_BB]], dtype=float)

    # Symmetrize (real Hermitian target)
    h_mat = 0.5 * (h_mat + h_mat.T)
    s_mat = 0.5 * (s_mat + s_mat.T)

    evals, evecs = solve_generalized_eigen_symm(h_mat, s_mat)

    print("\nGeneralized EVP: H x = e S x")
    print("H =\n", h_mat)
    print("S =\n", s_mat)
    print("e (Eh) =", evals)
    print("e (microEh) =", evals * 1e6)
    print("e difference (microEh) =", (evals[1] - evals[0]) * 1e6)
    print("x (cols) =\n", evecs)

    # Supermolecular TDA excitation energies and splitting (dimer)
    sm_keys, sm_energies = run_supermolecular_tda(dimer, nstates=2)
    print("\nSupermolecular TDA excitation energies (dimer):")
    for k, e in zip(sm_keys, sm_energies):
        print(f"  {k} = {e:.10f} Eh")
    if len(sm_energies) >= 2:
        split = sm_energies[1] - sm_energies[0]
        print(f"Splitting (root2 - root1) = {split:.10f} Eh ({split*1e6:.6f} microEh)")


if __name__ == "__main__":
    main()
