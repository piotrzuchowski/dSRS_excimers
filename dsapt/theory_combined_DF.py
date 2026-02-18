from dataclasses import dataclass
import inspect
import time

import numpy as np

try:
    import opt_einsum as oe
except Exception:
    oe = None

# Optional opt_einsum acceleration (off by default).
USE_OPTEINSUM = True 
EINSUM_OPTIMIZE = "greedy"
TRACE_EINSUM = False
TRACE_EINSUM_MIN_MS = 0.0
TRACE_EINSUM_SHOW_EXPR = True
_TRACE_EINSUM_COUNTER = 0


def einsum(expr, *args):
    use_opt = USE_OPTEINSUM and oe is not None

    if not TRACE_EINSUM:
        if use_opt:
            return oe.contract(expr, *args, optimize=EINSUM_OPTIMIZE)
        return np.einsum(expr, *args)

    t0 = time.perf_counter()
    if use_opt:
        out = oe.contract(expr, *args, optimize=EINSUM_OPTIMIZE)
        backend = "opt_einsum"
    else:
        out = np.einsum(expr, *args)
        backend = "np.einsum"
    dt_ms = (time.perf_counter() - t0) * 1000.0

    if dt_ms >= TRACE_EINSUM_MIN_MS:
        global _TRACE_EINSUM_COUNTER
        _TRACE_EINSUM_COUNTER += 1
        frame = inspect.currentframe()
        caller = "unknown"
        if frame is not None and frame.f_back is not None:
            caller = frame.f_back.f_code.co_name
        del frame
        if TRACE_EINSUM_SHOW_EXPR:
            print(
                f"[theory_combined_DF] #{_TRACE_EINSUM_COUNTER:05d} "
                f"{caller}: {backend}('{expr}') {dt_ms:.1f} ms",
                flush=True,
            )
        else:
            print(
                f"[theory_combined_DF] #{_TRACE_EINSUM_COUNTER:05d} "
                f"{caller}: {backend} {dt_ms:.1f} ms",
                flush=True,
            )

    return out


@dataclass(frozen=True)
class TheoryInputs:
    c_A_ar: np.ndarray
    c_A_ra: np.ndarray
    c_B_sb: np.ndarray
    c_B_bs: np.ndarray
    s_ba: np.ndarray
    s_rs: np.ndarray
    s_as: np.ndarray
    s_rb: np.ndarray
    s_ab: np.ndarray
    s_sa: np.ndarray
    s_sr: np.ndarray
    s_br: np.ndarray
    vA_bb: np.ndarray
    vA_bs: np.ndarray
    vA_sb: np.ndarray
    vA_ss: np.ndarray
    vB_aa: np.ndarray
    vB_ra: np.ndarray
    vB_ar: np.ndarray
    vB_rr: np.ndarray
    V_0_: float
    Qaa: np.ndarray
    Qar: np.ndarray
    Qra: np.ndarray
    Qrr: np.ndarray
    Qbb: np.ndarray
    Qbs: np.ndarray
    Qsb: np.ndarray
    Qss: np.ndarray


@dataclass(frozen=True)
class TheoryDiagInputs:
    c_A_ar: np.ndarray
    c_A_ra: np.ndarray
    c_B_sb: np.ndarray
    c_B_bs: np.ndarray
    s_ab: np.ndarray
    s_ba: np.ndarray
    s_as: np.ndarray
    s_sa: np.ndarray
    s_br: np.ndarray
    s_rb: np.ndarray
    s_sr: np.ndarray
    s_rs: np.ndarray
    vA_bb: np.ndarray
    vA_bs: np.ndarray
    vA_sb: np.ndarray
    vA_ss: np.ndarray
    vB_aa: np.ndarray
    vB_ar: np.ndarray
    vB_ra: np.ndarray
    vB_rr: np.ndarray
    V_0_: float
    Qaa: np.ndarray
    Qar: np.ndarray
    Qra: np.ndarray
    Qrr: np.ndarray
    Qbb: np.ndarray
    Qbs: np.ndarray
    Qsb: np.ndarray
    Qss: np.ndarray


def compute_ca_p2_cb(inp: TheoryInputs):
    return -2 * einsum("ar,sb,rs,ba", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba)



def compute_ca_v_cb(inp: TheoryInputs):
    return 4 * einsum("ar,sb,Qra,Qbs", inp.c_A_ar, inp.c_B_sb, inp.Qra, inp.Qbs)



def compute_cb_v_ca(inp: TheoryInputs):
    return 4 * einsum("bs,ra,Qar,Qsb", inp.c_B_bs, inp.c_A_ra, inp.Qar, inp.Qsb)



def compute_cb_p2_ca(inp: TheoryInputs):
    return -2 * einsum("bs,ra,sr,ab", inp.c_B_bs, inp.c_A_ra, inp.s_sr, inp.s_ab)



def compute_ca_v_p2_cb(inp: TheoryInputs):
    return (
        +4 * einsum("ar,sb,Qra,Qbs", inp.c_A_ar, inp.c_B_sb, inp.Qra, inp.Qbs)
        -8 * einsum("ar,sb,rs,ba,Qcc,Qdd", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.Qaa, inp.Qbb)
        -8 * einsum("ar,sb,cs,bc,Qra,Qee", inp.c_A_ar, inp.c_B_sb, inp.s_as, inp.s_ba, inp.Qra, inp.Qbb)
        -8 * einsum("ar,sb,ca,rc,Qee,Qbs", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qaa, inp.Qbs)
        -8 * einsum("ar,sb,cd,dc,Qra,Qbs", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.Qra, inp.Qbs)
        -4 * einsum("ar,sb,rs,ca,Qdd,Qbc", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.Qaa, inp.Qbs)
        -4 * einsum("ar,sb,rs,ba,cc", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.vA_bb)
        -4 * einsum("ar,sb,rs,ba,cc", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.vB_aa)
        -4 * einsum("ar,sb,cs,ba,Qrc,Qdd", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.Qrr, inp.Qbb)
        -4 * einsum("ar,sb,cs,dc,Qra,Qbd", inp.c_A_ar, inp.c_B_sb, inp.s_as, inp.s_sa, inp.Qra, inp.Qbs)
        -4 * einsum("ar,sb,cs,bc,ra", inp.c_A_ar, inp.c_B_sb, inp.s_as, inp.s_ba, inp.vB_ra)
        -4 * einsum("ar,sb,ca,rc,bs", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.vA_bs)
        -4 * einsum("ar,sb,ca,dc,Qrd,Qbs", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qrr, inp.Qbs)
        -2 * einsum(",ar,sb,rs,ba", inp.V_0_, inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba)
        -2 * einsum("ar,sb,rs,ca,bc", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.vA_bs)
        -2 * einsum("ar,sb,cs,da,Qrc,Qbd", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.Qrr, inp.Qbs)
        -2 * einsum("ar,sb,cs,ba,rc", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.vB_rr)
        -2 * einsum("ar,sb,bc,rd,Qca,Qds", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qaa, inp.Qbs)
        +2 * einsum("ar,sb,rs,cd,Qda,Qbc", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.Qaa, inp.Qbs)
        +2 * einsum("ar,sb,rs,bc,ca", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.vB_aa)
        +2 * einsum("ar,sb,ba,rc,cs", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.vA_bs)
        +2 * einsum("ar,sb,ba,cd,Qrc,Qds", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qrr, inp.Qbs)
        +4 * einsum("ar,sb,rs,bc,Qca,Qee", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.Qaa, inp.Qbb)
        +4 * einsum("ar,sb,ba,rc,Qdd,Qcs", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qaa, inp.Qbs)
        +4 * einsum("ar,sb,bc,ce,Qra,Qes", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.Qra, inp.Qbs)
        +4 * einsum("ar,sb,cd,rc,Qda,Qbs", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qaa, inp.Qbs)
    )



def compute_cb_v_p2_ca(inp: TheoryInputs):
    return (
        +4 * einsum("ra,bs,Qar,Qsb", inp.c_A_ra, inp.c_B_bs, inp.Qar, inp.Qsb)
        -8 * einsum("ra,bs,sr,ab,Qcc,Qdd", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.Qaa, inp.Qbb)
        -8 * einsum("ra,bs,cr,ac,Qee,Qsb", inp.c_A_ra, inp.c_B_bs, inp.s_br, inp.s_ab, inp.Qaa, inp.Qsb)
        -8 * einsum("ra,bs,sc,cb,Qar,Qee", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.Qar, inp.Qbb)
        -8 * einsum("ra,bs,cd,dc,Qar,Qsb", inp.c_A_ra, inp.c_B_bs, inp.s_ba, inp.s_ab, inp.Qar, inp.Qsb)
        -4 * einsum("ra,bs,sr,cb,Qac,Qdd", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_rb, inp.Qar, inp.Qbb)
        -4 * einsum("ra,bs,sr,ab,cc", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.vA_bb)
        -4 * einsum("ra,bs,sr,ab,cc", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.vB_aa)
        -4 * einsum("ra,bs,cr,ab,Qdd,Qsc", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.Qaa, inp.Qss)
        -4 * einsum("ra,bs,cr,dc,Qad,Qsb", inp.c_A_ra, inp.c_B_bs, inp.s_br, inp.s_rb, inp.Qar, inp.Qsb)
        -4 * einsum("ra,bs,cr,ac,sb", inp.c_A_ra, inp.c_B_bs, inp.s_br, inp.s_ab, inp.vA_sb)
        -4 * einsum("ra,bs,sc,cb,ar", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.vB_ar)
        -4 * einsum("ra,bs,cd,db,Qar,Qsc", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.Qar, inp.Qss)
        -2 * einsum(",ra,bs,sr,ab", inp.V_0_, inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab)
        -2 * einsum("ra,bs,sr,cb,ac", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_rb, inp.vB_ar)
        -2 * einsum("ra,bs,cr,db,Qad,Qsc", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_rb, inp.Qar, inp.Qss)
        -2 * einsum("ra,bs,cr,ab,sc", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.vA_ss)
        -2 * einsum("ra,bs,sc,ad,Qcr,Qdb", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.Qar, inp.Qbb)
        +2 * einsum("ra,bs,sr,cd,Qac,Qdb", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_rb, inp.Qar, inp.Qbb)
        +2 * einsum("ra,bs,sr,ac,cb", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.vA_bb)
        +2 * einsum("ra,bs,sc,ab,cr", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.vB_ar)
        +2 * einsum("ra,bs,cd,ab,Qdr,Qsc", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.Qar, inp.Qss)
        +4 * einsum("ra,bs,sr,ac,Qdd,Qcb", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.Qaa, inp.Qbb)
        +4 * einsum("ra,bs,sc,ab,Qcr,Qee", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.Qar, inp.Qbb)
        +4 * einsum("ra,bs,sc,ce,Qar,Qeb", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.Qar, inp.Qbb)
        +4 * einsum("ra,bs,cd,ac,Qdr,Qsb", inp.c_A_ra, inp.c_B_bs, inp.s_ba, inp.s_ab, inp.Qar, inp.Qsb)
    )


# -----------------------------------------------------------------------------
# Convenience wrappers (naming clarity)
# -----------------------------------------------------------------------------


def compute_ca_vp2_only_cb(inp: TheoryInputs):
    """Return <C_A| V P2 |C_B> (VP2-only).

    Note: compute_ca_v_p2_cb() returns <C_A| V(1+P2) |C_B> for the off-diagonal
    block, i.e. it already includes the direct <C_A|V|C_B> term.
    """
    return compute_ca_v_p2_cb(inp) - compute_ca_v_cb(inp)



def compute_cb_vp2_only_ca(inp: TheoryInputs):
    """Return <C_B| V P2 |C_A> (VP2-only)."""
    return compute_cb_v_p2_ca(inp) - compute_cb_v_ca(inp)



def compute_ca_p2_ca(inp: TheoryDiagInputs):
    return (
        -4 * einsum("ar,ra,bc,cb", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab)
        -2 * einsum("ar,ca,bc,rb", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb)
        +2 * einsum("ar,rc,ba,cb", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab)
    )



def compute_ca_v_ca(inp: TheoryDiagInputs):
    return (
        -4 * einsum("ar,rc,Qca,Qbb", inp.c_A_ar, inp.c_A_ra, inp.Qaa, inp.Qbb)
        -2 * einsum("ar,rc,ca", inp.c_A_ar, inp.c_A_ra, inp.vB_aa)
        +2 * einsum(",ar,ra", inp.V_0_, inp.c_A_ar, inp.c_A_ra)
        +2 * einsum("ar,ca,rc", inp.c_A_ar, inp.c_A_ra, inp.vB_rr)
        +4 * einsum("ar,ra,bb", inp.c_A_ar, inp.c_A_ra, inp.vA_bb)
        +4 * einsum("ar,ra,cc", inp.c_A_ar, inp.c_A_ra, inp.vB_aa)
        +4 * einsum("ar,ca,Qrc,Qbb", inp.c_A_ar, inp.c_A_ra, inp.Qrr, inp.Qbb)
        +8 * einsum("ar,ra,Qcc,Qbb", inp.c_A_ar, inp.c_A_ra, inp.Qaa, inp.Qbb)
    )



def compute_ca_v_p2_ca(inp: TheoryDiagInputs):
    return (
        -16 * einsum("ar,ra,bc,cb,Qee,Qff", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.Qaa, inp.Qbb)
        -8 * einsum("ar,ra,sc,cb,Qee,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.Qaa, inp.Qbs)
        -8 * einsum("ar,ra,bc,db,Qcd,Qff", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.Qar, inp.Qbb)
        -8 * einsum("ar,ra,bc,cb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vA_bb)
        -8 * einsum("ar,ra,bc,cb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_aa)
        -8 * einsum("ar,ca,bc,rb,Qee,Qff", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.Qaa, inp.Qbb)
        -8 * einsum("ar,ca,bd,db,Qrc,Qff", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.Qrr, inp.Qbb)
        -8 * einsum("ar,cd,bc,db,Qra,Qgg", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_ab, inp.Qra, inp.Qbb)
        -8 * einsum("ar,cd,ba,rb,Qdc,Qff", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.Qar, inp.Qbb)
        -4 * einsum(",ar,ra,bc,cb", inp.V_0_, inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab)
        -4 * einsum("ar,ra,sc,db,Qcd,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_rb, inp.Qar, inp.Qbs)
        -4 * einsum("ar,ra,sc,cb,bs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.vA_bs)
        -4 * einsum("ar,ra,bc,db,cd", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.vB_ar)
        -4 * einsum("ar,ca,sc,rb,Qee,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sr, inp.s_rb, inp.Qaa, inp.Qbs)
        -4 * einsum("ar,ca,bc,rb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.vA_bb)
        -4 * einsum("ar,ca,bc,rb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.vB_aa)
        -4 * einsum("ar,ca,bc,eb,Qre,Qff", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.Qrr, inp.Qbb)
        -4 * einsum("ar,ca,sd,db,Qrc,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.Qrr, inp.Qbs)
        -4 * einsum("ar,ca,bd,db,rc", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_rr)
        -4 * einsum("ar,rc,bd,cb,Qda,Qgg", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.Qaa, inp.Qbb)
        -4 * einsum("ar,cd,sc,db,Qra,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sr, inp.s_ab, inp.Qra, inp.Qbs)
        -4 * einsum("ar,cd,bc,db,ra", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_ab, inp.vB_ra)
        -4 * einsum("ar,cd,sa,rb,Qdc,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_rb, inp.Qar, inp.Qbs)
        -4 * einsum("ar,cd,ba,rb,dc", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.vB_ar)
        -2 * einsum(",ar,ca,bc,rb", inp.V_0_, inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb)
        -2 * einsum("ar,ca,sc,rb,bs", inp.c_A_ar, inp.c_A_ra, inp.s_sr, inp.s_rb, inp.vA_bs)
        -2 * einsum("ar,ca,sc,eb,Qre,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sr, inp.s_rb, inp.Qrr, inp.Qbs)
        -2 * einsum("ar,ca,bc,eb,re", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.vB_rr)
        -2 * einsum("ar,rc,sd,cb,Qda,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.Qaa, inp.Qbs)
        -2 * einsum("ar,rc,bd,cb,da", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_aa)
        +2 * einsum(",ar,rc,ba,cb", inp.V_0_, inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab)
        +2 * einsum("ar,ca,sd,rb,Qdc,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_rb, inp.Qar, inp.Qbs)
        +2 * einsum("ar,ca,bd,rb,dc", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.vB_ar)
        +2 * einsum("ar,rc,sa,db,Qcd,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_rb, inp.Qar, inp.Qbs)
        +2 * einsum("ar,rc,sa,cb,bs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.vA_bs)
        +2 * einsum("ar,rc,ba,db,cd", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.vB_ar)
        +2 * einsum("ar,cd,sc,rb,Qda,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sr, inp.s_rb, inp.Qaa, inp.Qbs)
        +2 * einsum("ar,cd,bc,rb,da", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.vB_aa)
        +2 * einsum("ar,cd,sa,db,Qrc,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.Qrr, inp.Qbs)
        +2 * einsum("ar,cd,ba,db,rc", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_rr)
        +4 * einsum("ar,ca,bd,rb,Qdc,Qff", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.Qar, inp.Qbb)
        +4 * einsum("ar,rc,sa,cb,Qee,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.Qaa, inp.Qbs)
        +4 * einsum("ar,rc,ba,db,Qcd,Qff", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.Qar, inp.Qbb)
        +4 * einsum("ar,rc,ba,cb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vA_bb)
        +4 * einsum("ar,rc,ba,cb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_aa)
        +4 * einsum("ar,rc,sd,db,Qca,Qbs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.Qaa, inp.Qbs)
        +4 * einsum("ar,rc,bd,db,ca", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_aa)
        +4 * einsum("ar,cd,bc,rb,Qda,Qgg", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.Qaa, inp.Qbb)
        +4 * einsum("ar,cd,ba,db,Qrc,Qff", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.Qrr, inp.Qbb)
        +8 * einsum("ar,rc,ba,cb,Qee,Qff", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.Qaa, inp.Qbb)
        +8 * einsum("ar,rc,bd,db,Qca,Qgg", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.Qaa, inp.Qbb)
    )



def compute_cb_p2_cb(inp: TheoryDiagInputs):
    return (
        -4 * einsum("bs,sb,ca,ac", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab)
        -2 * einsum("bs,cb,ac,sa", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa)
        +2 * einsum("bs,sc,ca,ab", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab)
    )



def compute_cb_v_cb(inp: TheoryDiagInputs):
    return (
        -4 * einsum("bs,sc,Qaa,Qcb", inp.c_B_bs, inp.c_B_sb, inp.Qaa, inp.Qbb)
        -2 * einsum("bs,sc,cb", inp.c_B_bs, inp.c_B_sb, inp.vA_bb)
        +2 * einsum(",bs,sb", inp.V_0_, inp.c_B_bs, inp.c_B_sb)
        +2 * einsum("bs,cb,sc", inp.c_B_bs, inp.c_B_sb, inp.vA_ss)
        +4 * einsum("bs,sb,cc", inp.c_B_bs, inp.c_B_sb, inp.vA_bb)
        +4 * einsum("bs,sb,aa", inp.c_B_bs, inp.c_B_sb, inp.vB_aa)
        +4 * einsum("bs,cb,Qaa,Qsc", inp.c_B_bs, inp.c_B_sb, inp.Qaa, inp.Qss)
        +8 * einsum("bs,sb,Qaa,Qcc", inp.c_B_bs, inp.c_B_sb, inp.Qaa, inp.Qbb)
    )



def compute_cb_v_p2_cb(inp: TheoryDiagInputs):
    return (
        -16 * einsum("bs,sb,ca,ac,Qee,Qff", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.Qaa, inp.Qbb)
        -8 * einsum("bs,sb,ca,ad,Qee,Qdc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.Qaa, inp.Qbs)
        -8 * einsum("bs,sb,ca,rc,Qar,Qee", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qar, inp.Qbb)
        -8 * einsum("bs,sb,ca,ac,ee", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_bb)
        -8 * einsum("bs,sb,ca,ac,ee", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vB_aa)
        -8 * einsum("bs,cb,ac,sa,Qee,Qff", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.Qaa, inp.Qbb)
        -8 * einsum("bs,cb,da,ad,Qff,Qsc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.Qaa, inp.Qss)
        -8 * einsum("bs,cd,ac,da,Qgg,Qsb", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_ba, inp.Qaa, inp.Qsb)
        -8 * einsum("bs,cd,sa,ab,Qee,Qdc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.Qaa, inp.Qbs)
        -4 * einsum(",bs,sb,ca,ac", inp.V_0_, inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab)
        -4 * einsum("bs,sb,ca,rd,Qar,Qdc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_rb, inp.Qar, inp.Qbs)
        -4 * einsum("bs,sb,ca,ad,dc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.vA_bs)
        -4 * einsum("bs,sb,ca,rc,ar", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.vB_ar)
        -4 * einsum("bs,cb,rc,sa,Qar,Qee", inp.c_B_bs, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.Qar, inp.Qbb)
        -4 * einsum("bs,cb,ac,sa,ee", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.vA_bb)
        -4 * einsum("bs,cb,ac,sa,ee", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.vB_aa)
        -4 * einsum("bs,cb,ac,ea,Qff,Qse", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.Qaa, inp.Qss)
        -4 * einsum("bs,cb,da,rd,Qar,Qsc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qar, inp.Qss)
        -4 * einsum("bs,cb,da,ad,sc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_ss)
        -4 * einsum("bs,sc,ca,ae,Qff,Qeb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.Qaa, inp.Qbb)
        -4 * einsum("bs,cd,rc,da,Qar,Qsb", inp.c_B_bs, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.Qar, inp.Qsb)
        -4 * einsum("bs,cd,ac,da,sb", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_ba, inp.vA_sb)
        -4 * einsum("bs,cd,sa,rb,Qar,Qdc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_rb, inp.Qar, inp.Qbs)
        -4 * einsum("bs,cd,sa,ab,dc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.vA_bs)
        -2 * einsum(",bs,cb,ac,sa", inp.V_0_, inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa)
        -2 * einsum("bs,cb,rc,sa,ar", inp.c_B_bs, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.vB_ar)
        -2 * einsum("bs,cb,rc,ea,Qar,Qse", inp.c_B_bs, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.Qar, inp.Qss)
        -2 * einsum("bs,cb,ac,ea,se", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.vA_ss)
        -2 * einsum("bs,sc,ca,re,Qar,Qeb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qar, inp.Qbb)
        -2 * einsum("bs,sc,ca,ae,eb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_bb)
        +2 * einsum(",bs,sc,ca,ab", inp.V_0_, inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab)
        +2 * einsum("bs,cb,sa,rd,Qar,Qdc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_rb, inp.Qar, inp.Qbs)
        +2 * einsum("bs,cb,sa,ad,dc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.vA_bs)
        +2 * einsum("bs,sc,da,rb,Qar,Qcd", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_rb, inp.Qar, inp.Qbs)
        +2 * einsum("bs,sc,da,ab,cd", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.vA_bs)
        +2 * einsum("bs,sc,ca,rb,ar", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.vB_ar)
        +2 * einsum("bs,cd,rc,sa,Qar,Qdb", inp.c_B_bs, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.Qar, inp.Qbb)
        +2 * einsum("bs,cd,ac,sa,db", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.vA_bb)
        +2 * einsum("bs,cd,da,rb,Qar,Qsc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qar, inp.Qss)
        +2 * einsum("bs,cd,da,ab,sc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_ss)
        +4 * einsum("bs,cb,sa,ad,Qee,Qdc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.Qaa, inp.Qbs)
        +4 * einsum("bs,sc,da,ab,Qee,Qcd", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.Qaa, inp.Qbs)
        +4 * einsum("bs,sc,ca,rb,Qar,Qee", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qar, inp.Qbb)
        +4 * einsum("bs,sc,ca,ab,ee", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_bb)
        +4 * einsum("bs,sc,ca,ab,ee", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vB_aa)
        +4 * einsum("bs,sc,da,rd,Qar,Qcb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.Qar, inp.Qbb)
        +4 * einsum("bs,sc,da,ad,cb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_bb)
        +4 * einsum("bs,cd,ac,sa,Qff,Qdb", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.Qaa, inp.Qbb)
        +4 * einsum("bs,cd,da,ab,Qff,Qsc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.Qaa, inp.Qss)
        +8 * einsum("bs,sc,ca,ab,Qee,Qff", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.Qaa, inp.Qbb)
        +8 * einsum("bs,sc,da,ad,Qff,Qcb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.Qaa, inp.Qbb)
    )
