#!/usr/bin/env python3
"""
Step-by-step DF CIS-SAPT driver (start with ground-state E1).

Step 1: Ground-state E1 (Elst10 + Exch10) using helper_SAPT.
Step 2: (optional) DF CIS matrix elements using theory_combined_DF.
"""

import numpy as np
import psi4
import time

from helper_SAPT import helper_SAPT, sapt_printer, sapt_timer
from helper_SAPT_DF import helper_SAPT as helper_SAPT_DF
from df_e1_df import build_df_q_tensors, compute_exch10_abba_df, compute_vp2_linked_df
from theory_combined_DF import (
    TheoryInputs as DFTheoryInputs,
    TheoryDiagInputs as DFTheoryDiagInputs,
    compute_ca_p2_cb as df_ca_p2_cb,
    compute_cb_p2_ca as df_cb_p2_ca,
    compute_ca_v_cb as df_ca_v_cb,
    compute_cb_v_ca as df_cb_v_ca,
    compute_ca_v_p2_cb as df_ca_v_p2_cb,
    compute_cb_v_p2_ca as df_cb_v_p2_ca,
    compute_ca_p2_ca as df_ca_p2_ca,
    compute_ca_v_ca as df_ca_v_ca,
    compute_ca_v_p2_ca as df_ca_v_p2_ca,
    compute_ca_vp2_only_cb as df_ca_vp2_only_cb,
    compute_cb_vp2_only_ca as df_cb_vp2_only_ca,
)

import theory_combined_DF as tdf
import df_e1_df as dfe

tdf.USE_OPTEINSUM = True
dfe.USE_OPTEINSUM = True


np.set_printoptions(precision=5, linewidth=200, threshold=2000, suppress=True)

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


def setup_psi4():
    psi4.set_memory("2 GB")
    psi4.core.set_output_file("output.dat", False)
    psi4.set_options(
        {
            "basis": "jun-cc-pVDZ",
            "e_convergence": 1e-8,
            "d_convergence": 1e-8,
            "scf_type": "pk",
            "reference": "rhf",
        }
    )


def build_dimer():
    mol = psi4.geometry(WATER_DIMER_GEOM)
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

    log_step("Initializing helper_SAPT (non-DF)")
    sapt = helper_SAPT(dimer, memory=8, reference="RHF")
    log_step("Initializing helper_SAPT_DF (DF)")
    sapt_df = helper_SAPT_DF(dimer, memory=8, reference="RHF")
    log_step("SAPT helpers initialized")

    log_step("Computing ground-state E1 (Elst10 + Exch10)")
    elst10, exch10 = compute_ground_e1(sapt)
    log_step("Ground-state E1 computed")

    print("\nGround-state E1 (SAPT0 components)")
    print("-" * 70)
    sapt_printer("Elst10", elst10)
    sapt_printer("Exch10 (S^2)", exch10)
    sapt_printer("E1 total", elst10 + exch10)

    # Optional DF diagnostics (not a full Exch10 replacement).
    log_step("Building DF tensors for diagnostics")
    q = build_df_q_tensors(sapt_df, keys={"Qab", "Qba", "Qaa", "Qbs", "Qra", "Qar"})
    log_step("Computing DF diagnostics")
    exch10_abba_df = compute_exch10_abba_df(sapt_df, q)
    vp2_linked_df = compute_vp2_linked_df(sapt_df, q)
    log_step("DF diagnostics computed")
    print("\nDF diagnostics")
    print("-" * 70)
    print(f"Exch10_abba_df = {exch10_abba_df:+.10f} Eh")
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
    V_AA = timed("V_AA = <CA|V|CA>", df_ca_v_ca, df_diag_inputs)
    VP2_AA = timed("VP2_AA = <CA|VP2|CA>", df_ca_v_p2_ca, df_diag_inputs)

    print("\nDF CIS blocks (heuristic Q mapping):")
    print("-" * 70)
    print(f"  S_AA        = {S_AA:+.10f}")
    print(f"  S_AB        = {S_AB:+.10f}")
    print(f"  S_BA        = {S_BA:+.10f}")
    print(f"  V_AA        = {V_AA:+.10f}")
    print(f"  VP2_AA      = {VP2_AA:+.10f}")
    print(f"  V_AB        = {V_AB:+.10f}")
    print(f"  V_BA        = {V_BA:+.10f}")
    print(f"  V(1+P2)_AB  = {H_AB:+.10f}")
    print(f"  V(1+P2)_BA  = {H_BA:+.10f}")
    log_step(f"Done in {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
