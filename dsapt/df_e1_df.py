import numpy as np
import psi4

try:
    import opt_einsum as oe
except Exception:
    oe = None

# Optional opt_einsum acceleration (off by default).
USE_OPTEINSUM = True 
EINSUM_OPTIMIZE = "greedy"


def einsum(expr, *args):
    if USE_OPTEINSUM and oe is not None:
        return oe.contract(expr, *args, optimize=EINSUM_OPTIMIZE)
    return np.einsum(expr, *args, optimize=True)


def _require_q(q, names):
    missing = [name for name in names if name not in q]
    if missing:
        raise KeyError("Missing DF tensors: " + ", ".join(missing))
    return q


def build_df_q_tensors(sapt, keys=None):
    """
    Build metric-weighted DF 3-index tensors Q_{Q,p,q} in MO blocks.

    Index conventions (RHF):
      a: occ A, r: vir A, b: occ B, s: vir B

    Returns a dict with requested Q blocks.
    """
    if keys is None:
        keys = {
            "Qaa", "Qrr", "Qbb", "Qss",
            "Qab", "Qba",
            "Qar", "Qra",
            "Qbs", "Qsb",
        }

    # If the SAPT helper already provides DF integrals, use them directly.
    if hasattr(sapt, "df_ints"):
        mapping = {
            "Qaa": "aa",
            "Qrr": "rr",
            "Qbb": "bb",
            "Qss": "ss",
            "Qab": "ab",
            "Qba": "ba",
            "Qar": "ar",
            "Qra": "ra",
            "Qbs": "bs",
            "Qsb": "sb",
        }
        q = {}
        for key in keys:
            if key not in mapping:
                raise KeyError(f"Unsupported DF tensor key: {key}")
            q[key] = sapt.df_ints(mapping[key])
        return q

    # Build auxiliary basis. Prefer DF_BASIS_SAPT if set, else DF_BASIS_SCF.
    mol = sapt.dimer_wfn.molecule()
    primary = sapt.dimer_wfn.basisset()
    df_basis_sapt = psi4.core.get_global_option("DF_BASIS_SAPT")
    if df_basis_sapt:
        aux = psi4.core.BasisSet.build(
            mol,
            target=df_basis_sapt,
            other=df_basis_sapt,
            fitrole="RIFIT",
        )
    else:
        aux = psi4.core.BasisSet.build(
            mol,
            "DF_BASIS_SCF",
            "",
            "RIFIT",
            psi4.core.get_global_option("BASIS"),
            puream=primary.has_puream(),
        )

    mints = psi4.core.MintsHelper(primary)
    zero = psi4.core.BasisSet.zero_ao_basis_set()

    # Raw 3-index ERI (P|pq) and Coulomb metric (P|Q)
    # Use the same ordering as helper_SAPT_DF (aux, zero, ...).
    try:
        metric = mints.ao_eri(aux, zero, aux, zero)
        metric = np.squeeze(metric)  # (Q, Q)
        Ppq = mints.ao_eri(aux, zero, primary, primary)
        Ppq = np.squeeze(Ppq)  # (Q, p, q)
    except Exception:
        # Fallback to the psi4numpy ordering (zero, aux, ...).
        metric = mints.ao_eri(zero, aux, zero, aux)
        metric = np.squeeze(metric)
        Ppq = mints.ao_eri(zero, aux, primary, primary)
        Ppq = np.squeeze(Ppq)

    metric.power(-0.5, 1.0e-14)

    # Metric-weighted Q tensor: Q_{Q,p,q}
    Qpq = einsum("QP,Ppq->Qpq", metric, Ppq)

    # MO blocks from helper_SAPT (RHF)
    CoA = np.asarray(sapt.Co_A)
    CvA = np.asarray(sapt.Cv_A)
    CoB = np.asarray(sapt.Co_B)
    CvB = np.asarray(sapt.Cv_B)

    def transform(C_left, C_right):
        return einsum("Qpq,pi,qj->Qij", Qpq, C_left, C_right)

    q = {}
    if "Qaa" in keys:
        q["Qaa"] = transform(CoA, CoA)
    if "Qrr" in keys:
        q["Qrr"] = transform(CvA, CvA)
    if "Qbb" in keys:
        q["Qbb"] = transform(CoB, CoB)
    if "Qss" in keys:
        q["Qss"] = transform(CvB, CvB)
    if "Qab" in keys:
        q["Qab"] = transform(CoA, CoB)
    if "Qba" in keys:
        q["Qba"] = transform(CoB, CoA)
    if "Qar" in keys:
        q["Qar"] = transform(CoA, CvA)
    if "Qra" in keys:
        q["Qra"] = transform(CvA, CoA)
    if "Qbs" in keys:
        q["Qbs"] = transform(CoB, CvB)
    if "Qsb" in keys:
        q["Qsb"] = transform(CvB, CoB)

    return q


def compute_exch10_abba_df(sapt, q):
    """
    DF approximation to:
        exch10 = np.einsum("abba", vt_abba)
    where vt = v + one-electron(A/B) + nuclear pieces.
    """
    _require_q(q, ["Qab", "Qba"])

    nA = 2 * sapt.ndocc_A + sapt.nsocc_A
    nB = 2 * sapt.ndocc_B + sapt.nsocc_B

    s_ab = sapt.s("ab")
    s_ba = sapt.s("ba")
    vA_ba = sapt.potential("ba", "A") / nA
    vB_ab = sapt.potential("ab", "B") / nB

    eri_df = einsum("Qab,Qba->", q["Qab"], q["Qba"])
    one_A = einsum("ab,ba->", s_ab, vA_ba)
    one_B = einsum("ab,ba->", vB_ab, s_ba)
    nuc = sapt.vt_nuc_rep * einsum("ab,ba->", s_ab, s_ba)

    return eri_df + one_A + one_B + nuc


def compute_vp2_linked_df(sapt, q):
    """
    Linked part of <V P2> (DF), from symbolic derivation:
      -4 * einsum("sa,ab,cbcs", s_sa, s_ab, v_abas)
      -4 * einsum("ba,rb,acrc", s_ba, s_rb, v_abrb)
      -2 * einsum("sa,rb,abrs", s_sa, s_rb, v_abrs)
      -2 * einsum("sa,ab,bs", s_sa, s_ab, vA_bs)
      -2 * einsum("ba,rb,ar", s_ba, s_rb, vB_ar)
    with v_pqrs -> Q_pr * Q_qs.
    """
    _require_q(q, ["Qaa", "Qbs", "Qra", "Qar"])

    s_sa = sapt.s("sa")
    s_ab = sapt.s("ab")
    s_ba = sapt.s("ba")
    s_rb = sapt.s("rb")
    vA_bs = sapt.potential("bs", "A")
    vB_ar = sapt.potential("ar", "B")

    value = 0.0
    value += -4 * einsum("sa,ab,Qcc,Qbs->", s_sa, s_ab, q["Qaa"], q["Qbs"])
    value += -4 * einsum("ba,rb,Qac,Qrc->", s_ba, s_rb, q["Qaa"], q["Qra"])
    value += -2 * einsum("sa,rb,Qar,Qbs->", s_sa, s_rb, q["Qar"], q["Qbs"])
    value += -2 * einsum("sa,ab,bs->", s_sa, s_ab, vA_bs)
    value += -2 * einsum("ba,rb,ar->", s_ba, s_rb, vB_ar)
    return value
