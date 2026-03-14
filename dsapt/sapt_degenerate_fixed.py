#!/usr/bin/env python3
"""Degenerate SAPT (S2 + S4) CIS-coupling prototype.

This is a corrected version of `sapt_degenerate.py` with consistent use of
matrix-element routines from `theory_combined.py`.

Key convention:
  - functions named `*_v_p2_*` in theory_combined return
        <... | V (1 + P2) | ...>
    for OFF-diagonal (A<->B) blocks,
    i.e. they already INCLUDE the direct <...|V|...> term.
  - diagonal `*_v_p2_*` return only <...| V P2 | ...> and must be added to
    the separate <...|V|...> diagonal contribution.
  - `*_v_p4_*` terms are VP4-only and are always added explicitly.

Hence, off-diagonal H_AB/H_BA are assembled as
V + VP2 + VP4, where VP2 is extracted from `*_v_p2_* - *_v_*`.
"""

import numpy as np
import psi4

from .helper_SAPT import helper_SAPT, sapt_printer, sapt_timer
from . import theory_combined as tc
from .theory_combined import (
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
from . import theory_combined_P4_adapter as p4_adapter
from .theory_combined_P4_adapter import (
    compute_ca_p4_cb,
    compute_ca_p4_ca,
    compute_ca_v_p4_cb,
    compute_ca_v_p4_ca,
    compute_cb_p4_ca,
    compute_cb_p4_cb,
    compute_cb_v_p4_ca,
    compute_cb_v_p4_cb,
)


np.set_printoptions(precision=5, linewidth=200, threshold=2000, suppress=True)

USE_P4_TERMS = True
# Debug/progress toggles for long tensor contractions.
TRACE_CONTRACTIONS = True
TRACE_CONTRACTIONS_MIN_MS = 250.0
TRACE_CONTRACTIONS_SHOW_EXPR = False
TRACE_P4_TERMS = True
TRACE_P4_MIN_MS = 0.0

tc.TRACE_EINSUM = TRACE_CONTRACTIONS
tc.TRACE_EINSUM_MIN_MS = TRACE_CONTRACTIONS_MIN_MS
tc.TRACE_EINSUM_SHOW_EXPR = TRACE_CONTRACTIONS_SHOW_EXPR
p4_adapter.TRACE_P4_TERMS = TRACE_P4_TERMS
p4_adapter.TRACE_P4_MIN_MS = TRACE_P4_MIN_MS
p4_adapter.SHOW_P4_PROGRESS = TRACE_P4_TERMS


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
O    0.00000000  5.00000000   0.00000000
H    1.80800000  5.00000000   0.00000000
H   -0.46410000  5.00000000  -1.74830000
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
            "basis": "aug-cc-pVDZ",
            "e_convergence": 1e-8,
            "d_convergence": 1e-8,
            "reference": "rhf",
        }
    )


def build_dimer(geom=None):
    # mol = psi4.geometry(geom or WATER_DIMER_GEOM)
    mol = psi4.geometry(DIMER_GEOM_7)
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
        v_abrs=sapt.v("abrs"),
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


def diagonalize_cis_blocks(H_AA, H_AB, H_BA, H_BB, S_AA, S_AB, S_BA, S_BB):
    h_mat = np.array([[H_AA, H_AB], [H_BA, H_BB]], dtype=float)
    s_mat = np.array([[S_AA, S_AB], [S_BA, S_BB]], dtype=float)
    h_mat = 0.5 * (h_mat + h_mat.T)
    s_mat = 0.5 * (s_mat + s_mat.T)
    evals, evecs = solve_generalized_eigen_symm(h_mat, s_mat)
    return h_mat, s_mat, evals, evecs


def lowdin_population_rows(model, s_mat, evecs):
    ew, u = np.linalg.eigh(s_mat)
    ew = np.clip(ew, 0.0, None)
    s_half = (u * np.sqrt(ew)) @ u.T
    rows = []
    for idx in range(evecs.shape[1]):
        x = evecs[:, idx].real
        x_tilde = s_half @ x
        weights = np.abs(x_tilde) ** 2
        norm = weights.sum()
        if norm > 0.0:
            weights = weights / norm
        rows.append(
            [
                model,
                f"state {idx + 1}",
                f"{x[0]:+.6f}",
                f"{x[1]:+.6f}",
                f"{x_tilde[0]:+.6f}",
                f"{x_tilde[1]:+.6f}",
                f"{weights[0]:.6f}",
                f"{weights[1]:.6f}",
            ]
        )
    return rows


def print_table(title, headers, rows):
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in str_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(row):
        return " | ".join(cell.rjust(widths[i]) for i, cell in enumerate(row))

    header = fmt_row(headers)
    sep = "-+-".join("-" * w for w in widths)

    print(f"\n{title}")
    print(header)
    print(sep)
    for row in str_rows:
        print(fmt_row(row))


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

    # Base terms for S^2 model
    P2_AA = compute_ca_p2_ca(diag_inputs)
    P2_BB = compute_cb_p2_cb(diag_inputs)
    P2_AB = compute_ca_p2_cb(cis_inputs)
    P2_BA = compute_cb_p2_ca(cis_inputs)

    V_AA = compute_ca_v_ca(diag_inputs)
    VP2_AA = compute_ca_v_p2_ca(diag_inputs)

    V_BB = compute_cb_v_cb(diag_inputs)
    VP2_BB = compute_cb_v_p2_cb(diag_inputs)

    # Off-diagonal:
    #   compute_*_v_p2_* returns V + VP2, so extract VP2-only first.
    V_AB = compute_ca_v_cb(cis_inputs)
    V_BA = compute_cb_v_ca(cis_inputs)
    VP2_AB = compute_ca_v_p2_cb(cis_inputs) - V_AB
    VP2_BA = compute_cb_v_p2_ca(cis_inputs) - V_BA

    # S^4 corrections (added on top of S^2 model)
    if USE_P4_TERMS:
        P4_AA = compute_ca_p4_ca(diag_inputs)
        P4_BB = compute_cb_p4_cb(diag_inputs)
        P4_AB = compute_ca_p4_cb(cis_inputs)
        P4_BA = compute_cb_p4_ca(cis_inputs)
        VP4_AA = compute_ca_v_p4_ca(diag_inputs)
        VP4_BB = compute_cb_v_p4_cb(diag_inputs)
        VP4_AB = compute_ca_v_p4_cb(cis_inputs)
        VP4_BA = compute_cb_v_p4_ca(cis_inputs)
    else:
        P4_AA = P4_BB = P4_AB = P4_BA = 0.0
        VP4_AA = VP4_BB = VP4_AB = VP4_BA = 0.0

    # Step 1: S^2 diagonalization (V + VP2, and 1 + P2)
    S2_AA = 1.0 + P2_AA
    S2_BB = 1.0 + P2_BB
    S2_AB = P2_AB
    S2_BA = P2_BA
    H2_AA = V_AA + VP2_AA
    H2_BB = V_BB + VP2_BB
    H2_AB = V_AB + VP2_AB
    H2_BA = V_BA + VP2_BA

    _, s_mat_s2, evals_s2, evecs_s2 = diagonalize_cis_blocks(
        H2_AA, H2_AB, H2_BA, H2_BB, S2_AA, S2_AB, S2_BA, S2_BB
    )

    # Step 2: S^4 diagonalization (add P4 and VP4 on top)
    S4_AA = S2_AA + P4_AA
    S4_BB = S2_BB + P4_BB
    S4_AB = S2_AB + P4_AB
    S4_BA = S2_BA + P4_BA
    H4_AA = H2_AA + VP4_AA
    H4_BB = H2_BB + VP4_BB
    H4_AB = H2_AB + VP4_AB
    H4_BA = H2_BA + VP4_BA

    _, s_mat_s4, evals_s4, evecs_s4 = diagonalize_cis_blocks(
        H4_AA, H4_AB, H4_BA, H4_BB, S4_AA, S4_AB, S4_BA, S4_BB
    )

    # Pretty tables (microhartree columns)
    uh = 1e6
    h_rows = [
        ["AA", f"{V_AA*uh:+.6f}", f"{VP2_AA*uh:+.6f}", f"{VP4_AA*uh:+.6f}", f"{H2_AA*uh:+.6f}", f"{H4_AA*uh:+.6f}"],
        ["BB", f"{V_BB*uh:+.6f}", f"{VP2_BB*uh:+.6f}", f"{VP4_BB*uh:+.6f}", f"{H2_BB*uh:+.6f}", f"{H4_BB*uh:+.6f}"],
        ["AB", f"{V_AB*uh:+.6f}", f"{VP2_AB*uh:+.6f}", f"{VP4_AB*uh:+.6f}", f"{H2_AB*uh:+.6f}", f"{H4_AB*uh:+.6f}"],
        ["BA", f"{V_BA*uh:+.6f}", f"{VP2_BA*uh:+.6f}", f"{VP4_BA*uh:+.6f}", f"{H2_BA*uh:+.6f}", f"{H4_BA*uh:+.6f}"],
    ]
    print_table(
        "Hamiltonian Terms (microEh)",
        ["Block", "V", "VP2", "VP4", "H (S^2)", "H (S^4)"],
        h_rows,
    )

    s_rows = [
        ["AA (S-1)", f"{P2_AA*uh:+.6f}", f"{P4_AA*uh:+.6f}", f"{(S2_AA-1.0)*uh:+.6f}", f"{(S4_AA-1.0)*uh:+.6f}"],
        ["BB (S-1)", f"{P2_BB*uh:+.6f}", f"{P4_BB*uh:+.6f}", f"{(S2_BB-1.0)*uh:+.6f}", f"{(S4_BB-1.0)*uh:+.6f}"],
        ["AB (S)", f"{P2_AB*uh:+.6f}", f"{P4_AB*uh:+.6f}", f"{S2_AB*uh:+.6f}", f"{S4_AB*uh:+.6f}"],
        ["BA (S)", f"{P2_BA*uh:+.6f}", f"{P4_BA*uh:+.6f}", f"{S2_BA*uh:+.6f}", f"{S4_BA*uh:+.6f}"],
    ]
    print_table(
        "Overlap Terms (micro)",
        ["Block", "P2", "P4", "S (S^2)", "S (S^4)"],
        s_rows,
    )

    split_s2 = evals_s2[1] - evals_s2[0]
    split_s4 = evals_s4[1] - evals_s4[0]
    e_rows = [
        ["S^2 only", f"{evals_s2[0]*uh:+.6f}", f"{evals_s2[1]*uh:+.6f}", f"{split_s2*uh:+.6f}"],
        ["S^4 added", f"{evals_s4[0]*uh:+.6f}", f"{evals_s4[1]*uh:+.6f}", f"{split_s4*uh:+.6f}"],
        ["S^4 - S^2", f"{(evals_s4[0]-evals_s2[0])*uh:+.6f}", f"{(evals_s4[1]-evals_s2[1])*uh:+.6f}", f"{(split_s4-split_s2)*uh:+.6f}"],
    ]
    print_table(
        "Eigenvalues (microEh)",
        ["Model", "e1", "e2", "Delta (e2-e1)"],
        e_rows,
    )

    pop_rows = []
    pop_rows.extend(lowdin_population_rows("S^2 only", s_mat_s2, evecs_s2))
    pop_rows.extend(lowdin_population_rows("S^4 added", s_mat_s4, evecs_s4))
    print_table(
        "State Decomposition In Orthonormal Diabatic Basis",
        ["Model", "State", "x_A", "x_B", "x~_A", "x~_B", "w_A", "w_B"],
        pop_rows,
    )

    print(f"\nEigenvalue splitting change S^4 - S^2: {(split_s4 - split_s2)*uh:+.6f} microEh")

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
