#!/usr/bin/env python3
"""
Step-by-step DF CIS-SAPT driver (start with ground-state E1).

Step 1: Ground-state E1 (Elst10 + Exch10) using helper_SAPT.
Step 2: (optional) DF CIS matrix elements using theory_combined_DF.
"""

import numpy as np
import psi4
import time
import os
import shutil

from .helper_SAPT import helper_SAPT, sapt_printer, sapt_timer
from .helper_SAPT_DF import helper_SAPT as helper_SAPT_DF
from .df_e1_df import build_df_q_tensors, compute_vp2_linked_df
from .theory_combined_DF import (
    TheoryInputs as DFTheoryInputs,
    TheoryDiagInputs as DFTheoryDiagInputs,
    compute_ca_p2_cb as df_ca_p2_cb,
    compute_cb_p2_ca as df_cb_p2_ca,
    compute_cb_p2_cb as df_cb_p2_cb,
    compute_ca_v_cb as df_ca_v_cb,
    compute_cb_v_ca as df_cb_v_ca,
    compute_cb_v_cb as df_cb_v_cb,
    compute_ca_v_p2_cb as df_ca_v_p2_cb,
    compute_cb_v_p2_ca as df_cb_v_p2_ca,
    compute_cb_v_p2_cb as df_cb_v_p2_cb,
    compute_ca_p2_ca as df_ca_p2_ca,
    compute_ca_v_ca as df_ca_v_ca,
    compute_ca_v_p2_ca as df_ca_v_p2_ca,
    compute_ca_vp2_only_cb as df_ca_vp2_only_cb,
    compute_cb_vp2_only_ca as df_cb_vp2_only_ca,
)
from .theory_combined import (
    TheoryInputs as NDFTheoryInputs,
    TheoryDiagInputs as NDFTheoryDiagInputs,
    compute_ca_p2_ca as ndf_ca_p2_ca,
    compute_ca_v_ca as ndf_ca_v_ca,
    compute_ca_v_p2_ca as ndf_ca_v_p2_ca,
    compute_ca_p2_cb as ndf_ca_p2_cb,
    compute_ca_v_cb as ndf_ca_v_cb,
    compute_ca_v_p2_cb as ndf_ca_v_p2_cb,
    compute_cb_p2_ca as ndf_cb_p2_ca,
    compute_cb_v_ca as ndf_cb_v_ca,
    compute_cb_v_p2_ca as ndf_cb_v_p2_ca,
)

from . import theory_combined_DF as tdf
from . import theory_combined as tndf
from . import df_e1_df as dfe

tdf.USE_OPTEINSUM = True
dfe.USE_OPTEINSUM = True

USE_NON_DF = True  
RUN_V_AA_TEST = True 
RUN_ALL_TERM_TESTS = True  
# Debug/progress toggles for long tensor contractions.
TRACE_CONTRACTIONS = True 
TRACE_CONTRACTIONS_MIN_MS = 250.0
TRACE_CONTRACTIONS_SHOW_EXPR = False

tdf.TRACE_EINSUM = TRACE_CONTRACTIONS
tdf.TRACE_EINSUM_MIN_MS = TRACE_CONTRACTIONS_MIN_MS
tdf.TRACE_EINSUM_SHOW_EXPR = TRACE_CONTRACTIONS_SHOW_EXPR
tndf.TRACE_EINSUM = TRACE_CONTRACTIONS
tndf.TRACE_EINSUM_MIN_MS = TRACE_CONTRACTIONS_MIN_MS
tndf.TRACE_EINSUM_SHOW_EXPR = TRACE_CONTRACTIONS_SHOW_EXPR

np.set_printoptions(precision=5, linewidth=200, threshold=2000, suppress=True)

BASIS_PRIMARY = "aug-cc-pVDZ"
BASIS_DF = "aug-cc-pVTZ-RI"
SCRATCH_DIR = os.environ.get("PSI_SCRATCH", os.path.join(os.getcwd(), "psi4_scratch"))
DF_INTS_IO = None  # set to "MEMORY" to force in-core if you have enough RAM
BLOCK_MODEL = "s2"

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

WATER_DIMER_GEOM = """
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

def setup_psi4():
    psi4.set_memory("20 GB")
    psi4.core.set_num_threads(8)
    psi4.core.set_output_file("output.dat", False)
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    psi4.core.IOManager.shared_object().set_default_path(SCRATCH_DIR)
    psi4.set_options(
        {
            "basis": BASIS_PRIMARY,
            "e_convergence": 1e-8,
            "d_convergence": 1e-8,
            "scf_type": "pk",
            "reference": "rhf",
            "df_basis_scf": BASIS_DF,
            "df_basis_sapt": BASIS_DF,
        }
    )
    if DF_INTS_IO is not None:
        psi4.set_options({"df_ints_io": DF_INTS_IO})


def build_dimer():
    mol = psi4.geometry(DIMER_GEOM_7)
    mol.reset_point_group("c1")
    mol.update_geometry()
    return mol


def log_step(msg):
    print(f"[df-cis-sapt] {msg}", flush=True)


def timed(label, fn, *args):
    log_step(f"{label} ...")
    t = time.time()
    val = fn(*args)
    log_step(f"{label} done in {time.time() - t:.2f} s")
    return val


def estimate_df_peak_disk_gb(mol, safety_factor=2.0):
    primary = psi4.core.BasisSet.build(mol, "BASIS", BASIS_PRIMARY)
    aux = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", BASIS_DF)
    nbf = primary.nbf()
    naux = aux.nbf()

    three_center_bytes = naux * nbf * nbf * 8
    metric_bytes = naux * naux * 8
    est_bytes = (three_center_bytes + metric_bytes) * safety_factor

    details = {
        "nbf": nbf,
        "naux": naux,
        "three_center_gb": three_center_bytes / (1024**3),
        "metric_gb": metric_bytes / (1024**3),
        "safety_factor": safety_factor,
    }
    return est_bytes / (1024**3), details


def estimate_non_df_peak_disk_gb(mol, safety_factor=2.0):
    primary = psi4.core.BasisSet.build(mol, "BASIS", BASIS_PRIMARY)
    nbf = primary.nbf()
    eri_bytes = (nbf**4) * 8
    est_bytes = eri_bytes * safety_factor
    details = {
        "nbf": nbf,
        "eri_gb": eri_bytes / (1024**3),
        "safety_factor": safety_factor,
    }
    return est_bytes / (1024**3), details


def check_disk_budget(mol, limit_gb=10.0):
    try:
        usage = shutil.disk_usage(SCRATCH_DIR)
        free_gb = usage.free / (1024**3)
    except FileNotFoundError:
        usage = shutil.disk_usage(os.path.dirname(SCRATCH_DIR))
        free_gb = usage.free / (1024**3)

    if USE_NON_DF:
        est_gb, details = estimate_non_df_peak_disk_gb(mol)
        log_step(
            "Estimated non-DF peak disk: "
            f"{est_gb:.2f} GB (nbf={details['nbf']}, safety x{details['safety_factor']})"
        )
    else:
        est_gb, details = estimate_df_peak_disk_gb(mol)
        log_step(
            "Estimated DF peak disk: "
            f"{est_gb:.2f} GB (nbf={details['nbf']}, naux={details['naux']}, "
            f"3c={details['three_center_gb']:.2f} GB, "
            f"metric={details['metric_gb']:.2f} GB, safety x{details['safety_factor']})"
        )

    log_step(f"Scratch path: {SCRATCH_DIR}")
    log_step(f"Free space on scratch volume: {free_gb:.2f} GB")

    if est_gb > limit_gb:
        log_step(
            f"WARNING: Estimated peak disk {est_gb:.2f} GB exceeds limit {limit_gb:.2f} GB. Continuing."
        )
    if est_gb > free_gb:
        log_step(
            f"WARNING: Estimated peak disk {est_gb:.2f} GB exceeds free space {free_gb:.2f} GB on scratch. Continuing."
        )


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
    return x_vec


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


def build_df_inputs_from_sapt(sapt_df, c_A_ar, c_B_sb):
    q = {
        "Qaa": sapt_df.df_ints("aa"),
        "Qar": sapt_df.df_ints("ar"),
        "Qra": sapt_df.df_ints("ra"),
        "Qrr": sapt_df.df_ints("rr"),
        "Qbb": sapt_df.df_ints("bb"),
        "Qbs": sapt_df.df_ints("bs"),
        "Qsb": sapt_df.df_ints("sb"),
        "Qss": sapt_df.df_ints("ss"),
    }

    df_inputs = DFTheoryInputs(
        c_A_ar=c_A_ar,
        c_A_ra=c_A_ar.T,
        c_B_sb=c_B_sb,
        c_B_bs=c_B_sb.T,
        s_ba=sapt_df.s("ba"),
        s_rs=sapt_df.s("rs"),
        s_as=sapt_df.s("as"),
        s_rb=sapt_df.s("rb"),
        s_ab=sapt_df.s("ab"),
        s_sa=sapt_df.s("sa"),
        s_sr=sapt_df.s("sr"),
        s_br=sapt_df.s("br"),
        vA_bb=sapt_df.potential("bb", "A"),
        vA_bs=sapt_df.potential("bs", "A"),
        vA_sb=sapt_df.potential("sb", "A"),
        vA_ss=sapt_df.potential("ss", "A"),
        vB_aa=sapt_df.potential("aa", "B"),
        vB_ra=sapt_df.potential("ra", "B"),
        vB_ar=sapt_df.potential("ar", "B"),
        vB_rr=sapt_df.potential("rr", "B"),
        V_0_=sapt_df.nuc_rep,
        **q,
    )

    df_diag_inputs = DFTheoryDiagInputs(
        c_A_ar=c_A_ar,
        c_A_ra=c_A_ar.T,
        c_B_sb=c_B_sb,
        c_B_bs=c_B_sb.T,
        s_ab=sapt_df.s("ab"),
        s_ba=sapt_df.s("ba"),
        s_as=sapt_df.s("as"),
        s_sa=sapt_df.s("sa"),
        s_br=sapt_df.s("br"),
        s_rb=sapt_df.s("rb"),
        s_sr=sapt_df.s("sr"),
        s_rs=sapt_df.s("rs"),
        vA_bb=sapt_df.potential("bb", "A"),
        vA_bs=sapt_df.potential("bs", "A"),
        vA_sb=sapt_df.potential("sb", "A"),
        vA_ss=sapt_df.potential("ss", "A"),
        vB_aa=sapt_df.potential("aa", "B"),
        vB_ar=sapt_df.potential("ar", "B"),
        vB_ra=sapt_df.potential("ra", "B"),
        vB_rr=sapt_df.potential("rr", "B"),
        V_0_=sapt_df.nuc_rep,
        **q,
    )

    return df_inputs, df_diag_inputs


def build_non_df_diag_inputs(sapt, c_A_ar, c_B_sb):
    return NDFTheoryDiagInputs(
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


def build_non_df_inputs(sapt, c_A_ar, c_B_sb):
    return NDFTheoryInputs(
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


def compare_term(label, ndf_val, df_val):
    diff = df_val - ndf_val
    rel = diff / ndf_val if ndf_val != 0 else np.nan
    print(f"{label:12s} nDF = {ndf_val:+.10f} Eh   DF = {df_val:+.10f} Eh")
    print(f"{'':12s} diff = {diff:+.10f} Eh   rel = {rel:+.6e}")


def solve_generalized_eigen_symm(h_mat, s_mat):
    """Solve symmetric generalized EVP: H x = e S x."""
    try:
        L = np.linalg.cholesky(s_mat)
        tmp = np.linalg.solve(L, h_mat)
        A = np.linalg.solve(L, tmp.T).T
        evals, y = np.linalg.eigh(A)
        x = np.linalg.solve(L.T, y)
        return evals, x
    except np.linalg.LinAlgError:
        s_inv_h = np.linalg.solve(s_mat, h_mat)
        evals, evecs = np.linalg.eig(s_inv_h)
        idx = np.argsort(evals.real)
        return evals[idx].real, evecs[:, idx].real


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


def assemble_block_matrices(V_AA, V_AB, V_BA, V_BB, VP2_AA, VP2_AB, VP2_BA, VP2_BB, S_AA, S_AB, S_BA, S_BB):
    model = BLOCK_MODEL.strip().lower()
    if model == "s2":
        h_blocks = (V_AA + VP2_AA, V_AB + VP2_AB, V_BA + VP2_BA, V_BB + VP2_BB)
        s_blocks = (S_AA, S_AB, S_BA, S_BB)
        label = "S^2 only"
    elif model == "no-p2":
        h_blocks = (V_AA, V_AB, V_BA, V_BB)
        s_blocks = (1.0, 0.0, 0.0, 1.0)
        label = "No P2"
    else:
        raise ValueError(f"Unsupported BLOCK_MODEL '{BLOCK_MODEL}'.")
    return label, h_blocks, s_blocks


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
    elst_timer = sapt_timer("elst10")
    elst10 = 4 * np.einsum("abab", sapt.vt("abab"))
    elst_timer.stop()

    # Exchange (Exch10, S^2)
    exch_timer = sapt_timer("exch10")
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
    exch_timer.stop()

    return elst10, exch10


def main():
    t0 = time.time()
    log_step("Starting run")
    setup_psi4()
    log_step("Psi4 setup complete")
    dimer = build_dimer()
    log_step("Dimer built")
    check_disk_budget(dimer, limit_gb=10.0)

    if USE_NON_DF:
        log_step("Initializing helper_SAPT (non-DF)")
        sapt = helper_SAPT(dimer, memory=8, reference="RHF")
    else:
        sapt = None
    log_step("Initializing helper_SAPT_DF (DF)")
    sapt_df = helper_SAPT_DF(dimer, memory=8, reference="RHF")
    log_step("SAPT helpers initialized")

    if USE_NON_DF:
        log_step("Computing ground-state E1 (Elst10 + Exch10)")
        elst10, exch10 = compute_ground_e1(sapt)
        log_step("Ground-state E1 computed")

        print("\nGround-state E1 (SAPT0 components)")
        print("-" * 70)
        sapt_printer("Elst10", elst10)
        sapt_printer("Exch10 (S^2)", exch10)
        sapt_printer("E1 total", elst10 + exch10)
    else:
        log_step("Skipping non-DF helper_SAPT and ground-state E1")

    # Optional DF diagnostics (not a full Exch10 replacement).
    log_step("Building DF tensors for diagnostics")
    q = build_df_q_tensors(sapt_df, keys={"Qaa", "Qbs", "Qra", "Qar"})
    log_step("Computing DF diagnostics")
    vp2_linked_df = compute_vp2_linked_df(sapt_df, q)
    log_step("DF diagnostics computed")
    print("\nDF diagnostics")
    print("-" * 70)
    print(f"VP2_linked_df  = {vp2_linked_df:+.10f} Eh")

    # Step 2 (optional): DF CIS matrix elements (heuristic Q mapping).
    cis_root = 1
    log_step("Building monomers")
    mon_a, mon_b = build_monomers(dimer)
    log_step("Running CIS/TDA for monomer A")
    x_a = run_cis_for_monomer(mon_a, nstates=5, root=cis_root)
    log_step("Running CIS/TDA for monomer B")
    x_b = run_cis_for_monomer(mon_b, nstates=5, root=cis_root)

    c_A_ar = x_a
    c_B_sb = x_b.T

    # Keep CIS normalization consistent with sapt_degenerate_fixed.
    norm_factor = 1.0 / np.sqrt(2.0)
    c_A_ar *= norm_factor
    c_B_sb *= norm_factor

    log_step("Building DF inputs (Q tensors + overlaps/potentials)")
    df_inputs, df_diag_inputs = build_df_inputs_from_sapt(sapt_df, c_A_ar, c_B_sb)
    log_step("Computing DF CIS blocks")

    S_AB = timed("S_AB = <CA|P2|CB>", df_ca_p2_cb, df_inputs)
    S_BA = timed("S_BA = <CB|P2|CA>", df_cb_p2_ca, df_inputs)

    V_AB = timed("V_AB = <CA|V|CB>", df_ca_v_cb, df_inputs)
    V_BA = timed("V_BA = <CB|V|CA>", df_cb_v_ca, df_inputs)

    VP2_AB = timed("VP2_AB = <CA|VP2|CB>", df_ca_vp2_only_cb, df_inputs)
    VP2_BA = timed("VP2_BA = <CB|VP2|CA>", df_cb_vp2_only_ca, df_inputs)
    H_AB = V_AB + VP2_AB
    H_BA = V_BA + VP2_BA

    S_AA = 1.0 + timed("S_AA = 1 + <CA|P2|CA>", df_ca_p2_ca, df_diag_inputs)
    S_BB = 1.0 + timed("S_BB = 1 + <CB|P2|CB>", df_cb_p2_cb, df_diag_inputs)
    V_AA = timed("V_AA = <CA|V|CA>", df_ca_v_ca, df_diag_inputs)
    V_BB = timed("V_BB = <CB|V|CB>", df_cb_v_cb, df_diag_inputs)
    VP2_AA = timed("VP2_AA = <CA|VP2|CA>", df_ca_v_p2_ca, df_diag_inputs)
    VP2_BB = timed("VP2_BB = <CB|VP2|CB>", df_cb_v_p2_cb, df_diag_inputs)
    H_AA = V_AA + VP2_AA
    H_BB = V_BB + VP2_BB

    model_label, h_blocks, s_blocks = assemble_block_matrices(
        V_AA, V_AB, V_BA, V_BB, VP2_AA, VP2_AB, VP2_BA, VP2_BB, S_AA, S_AB, S_BA, S_BB
    )
    H_AA_model, H_AB_model, H_BA_model, H_BB_model = h_blocks
    S_AA_model, S_AB_model, S_BA_model, S_BB_model = s_blocks

    log_step(f"Diagonalizing {model_label} CIS blocks")
    _, s_mat_s2, evals_s2, evecs_s2 = diagonalize_cis_blocks(
        H_AA_model, H_AB_model, H_BA_model, H_BB_model, S_AA_model, S_AB_model, S_BA_model, S_BB_model
    )
    split_s2 = evals_s2[1] - evals_s2[0]

    if USE_NON_DF and (RUN_V_AA_TEST or RUN_ALL_TERM_TESTS):
        log_step("Building non-DF inputs for term tests")
        ndf_inputs = build_non_df_inputs(sapt, c_A_ar, c_B_sb)
        ndf_diag_inputs = build_non_df_diag_inputs(sapt, c_A_ar, c_B_sb)

        print("\nNon-DF vs DF term comparisons")
        print("-" * 70)

        v_aa_ndf = timed("V_AA (non-DF)", ndf_ca_v_ca, ndf_diag_inputs)
        compare_term("V_AA", v_aa_ndf, V_AA)

        if RUN_ALL_TERM_TESTS:
            s_aa_ndf = 1.0 + timed("S_AA (non-DF)", ndf_ca_p2_ca, ndf_diag_inputs)
            compare_term("S_AA", s_aa_ndf, S_AA)

            vp2_aa_ndf = timed("VP2_AA (non-DF)", ndf_ca_v_p2_ca, ndf_diag_inputs)
            compare_term("VP2_AA", vp2_aa_ndf, VP2_AA)

            s_ab_ndf = timed("S_AB (non-DF)", ndf_ca_p2_cb, ndf_inputs)
            compare_term("S_AB", s_ab_ndf, S_AB)

            v_ab_ndf = timed("V_AB (non-DF)", ndf_ca_v_cb, ndf_inputs)
            compare_term("V_AB", v_ab_ndf, V_AB)

            vp2_ab_ndf = timed("VP2_AB (non-DF)", ndf_ca_v_p2_cb, ndf_inputs) - v_ab_ndf
            compare_term("VP2_AB", vp2_ab_ndf, VP2_AB)

            s_ba_ndf = timed("S_BA (non-DF)", ndf_cb_p2_ca, ndf_inputs)
            compare_term("S_BA", s_ba_ndf, S_BA)

            v_ba_ndf = timed("V_BA (non-DF)", ndf_cb_v_ca, ndf_inputs)
            compare_term("V_BA", v_ba_ndf, V_BA)

            vp2_ba_ndf = timed("VP2_BA (non-DF)", ndf_cb_v_p2_ca, ndf_inputs) - v_ba_ndf
            compare_term("VP2_BA", vp2_ba_ndf, VP2_BA)

    print("\nDF CIS blocks (heuristic Q mapping):")
    print("-" * 70)
    print(f"  S_AA        = {S_AA:+.10f}")
    print(f"  S_BB        = {S_BB:+.10f}")
    print(f"  S_AB        = {S_AB:+.10f}")
    print(f"  S_BA        = {S_BA:+.10f}")
    print(f"  V_AA        = {V_AA:+.10f}")
    print(f"  V_BB        = {V_BB:+.10f}")
    print(f"  VP2_AA      = {VP2_AA:+.10f}")
    print(f"  VP2_BB      = {VP2_BB:+.10f}")
    print(f"  V_AB        = {V_AB:+.10f}")
    print(f"  V_BA        = {V_BA:+.10f}")
    print(f"  V(1+P2)_AB  = {H_AB:+.10f}")
    print(f"  V(1+P2)_BA  = {H_BA:+.10f}")
    print(f"  Block model = {model_label}")

    uh = 1e6
    h_rows = [
        ["AA", f"{V_AA*uh:+.6f}", f"{VP2_AA*uh:+.6f}", f"{H_AA*uh:+.6f}"],
        ["BB", f"{V_BB*uh:+.6f}", f"{VP2_BB*uh:+.6f}", f"{H_BB*uh:+.6f}"],
        ["AB", f"{V_AB*uh:+.6f}", f"{VP2_AB*uh:+.6f}", f"{H_AB*uh:+.6f}"],
        ["BA", f"{V_BA*uh:+.6f}", f"{VP2_BA*uh:+.6f}", f"{H_BA*uh:+.6f}"],
    ]
    print_table(
        "Hamiltonian Terms (microEh, S^2)",
        ["Block", "V", "VP2", "H (S^2)"],
        h_rows,
    )

    p2_aa = S_AA - 1.0
    p2_bb = S_BB - 1.0
    s_rows = [
        ["AA (S-1)", f"{p2_aa*uh:+.6f}", f"{(S_AA-1.0)*uh:+.6f}"],
        ["BB (S-1)", f"{p2_bb*uh:+.6f}", f"{(S_BB-1.0)*uh:+.6f}"],
        ["AB (S)", f"{S_AB*uh:+.6f}", f"{S_AB*uh:+.6f}"],
        ["BA (S)", f"{S_BA*uh:+.6f}", f"{S_BA*uh:+.6f}"],
    ]
    print_table(
        "Overlap Terms (micro, S^2)",
        ["Block", "P2", "S (S^2)"],
        s_rows,
    )

    e_rows = [
        [model_label, f"{evals_s2[0]*uh:+.6f}", f"{evals_s2[1]*uh:+.6f}", f"{split_s2*uh:+.6f}"],
    ]
    print_table(
        "Eigenvalues (microEh)",
        ["Model", "e1", "e2", "Delta (e2-e1)"],
        e_rows,
    )

    pop_rows = lowdin_population_rows(model_label, s_mat_s2, evecs_s2)
    print_table(
        "State Decomposition In Orthonormal Diabatic Basis",
        ["Model", "State", "x_A", "x_B", "x~_A", "x~_B", "w_A", "w_B"],
        pop_rows,
    )

    sm_keys, sm_energies = run_supermolecular_tda(dimer, nstates=2)
    print("\nSupermolecular TDA excitation energies (dimer):")
    for k, e in zip(sm_keys, sm_energies):
        print(f"  {k} = {e:.10f} Eh")
    if len(sm_energies) >= 2:
        split_sm = sm_energies[1] - sm_energies[0]
        delta_split = split_s2 - split_sm
        print(f"Splitting (root2 - root1) = {split_sm:.10f} Eh ({split_sm*uh:.6f} microEh)")
        print(f"{model_label} split            = {split_s2:.10f} Eh ({split_s2*uh:.6f} microEh)")
        print(
            f"{model_label} - supermolecular = {delta_split:+.10f} Eh ({delta_split*uh:+.6f} microEh)"
        )
    log_step(f"Done in {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
