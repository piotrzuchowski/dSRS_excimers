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
                f"[theory_combined] #{_TRACE_EINSUM_COUNTER:05d} "
                f"{caller}: {backend}('{expr}') {dt_ms:.1f} ms",
                flush=True,
            )
        else:
            print(
                f"[theory_combined] #{_TRACE_EINSUM_COUNTER:05d} "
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
    v_rbas: np.ndarray
    v_abab: np.ndarray
    v_rbab: np.ndarray
    v_abas: np.ndarray
    v_rbrb: np.ndarray
    v_rbrs: np.ndarray
    v_asab: np.ndarray
    v_asas: np.ndarray
    v_asrb: np.ndarray
    v_asrs: np.ndarray
    v_abrb: np.ndarray
    v_abrs: np.ndarray
    vA_bb: np.ndarray
    vA_bs: np.ndarray
    vA_sb: np.ndarray
    vA_ss: np.ndarray
    vB_aa: np.ndarray
    vB_ra: np.ndarray
    vB_ar: np.ndarray
    vB_rr: np.ndarray
    V_0_: float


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
    v_abab: np.ndarray
    v_abas: np.ndarray
    v_abrb: np.ndarray
    v_abrs: np.ndarray
    v_rbab: np.ndarray
    v_rbas: np.ndarray
    v_rbrb: np.ndarray
    v_rbrs: np.ndarray
    v_asab: np.ndarray
    v_asas: np.ndarray
    v_asrb: np.ndarray
    v_asrs: np.ndarray
    vA_bb: np.ndarray
    vA_bs: np.ndarray
    vA_sb: np.ndarray
    vA_ss: np.ndarray
    vB_aa: np.ndarray
    vB_ar: np.ndarray
    vB_ra: np.ndarray
    vB_rr: np.ndarray
    V_0_: float


def compute_ca_p2_cb(inp: TheoryInputs):
    return -2 * einsum("ar,sb,rs,ba", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba)


def compute_ca_v_cb(inp: TheoryInputs):
    return 4 * einsum("ar,sb,rbas", inp.c_A_ar, inp.c_B_sb, inp.v_rbas)


def compute_cb_v_ca(inp: TheoryInputs):
    return 4 * einsum("bs,ra,asrb", inp.c_B_bs, inp.c_A_ra, inp.v_asrb)


def compute_cb_p2_ca(inp: TheoryInputs):
    return -2 * einsum("bs,ra,sr,ab", inp.c_B_bs, inp.c_A_ra, inp.s_sr, inp.s_ab)


def compute_ca_v_p2_cb(inp: TheoryInputs):
    return (
        +4 * einsum("ar,sb,rbas", inp.c_A_ar, inp.c_B_sb, inp.v_rbas)
        -8 * einsum("ar,sb,rs,ba,cdcd", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.v_abab)
        -8 * einsum("ar,sb,cs,bc,reae", inp.c_A_ar, inp.c_B_sb, inp.s_as, inp.s_ba, inp.v_rbab)
        -8 * einsum("ar,sb,ca,rc,ebes", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_abas)
        -8 * einsum("ar,sb,cd,dc,rbas", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.v_rbas)
        -4 * einsum("ar,sb,rs,ca,dbdc", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.v_abas)
        -4 * einsum("ar,sb,rs,ba,cc", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.vA_bb)
        -4 * einsum("ar,sb,rs,ba,cc", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.vB_aa)
        -4 * einsum("ar,sb,cs,ba,rdcd", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.v_rbrb)
        -4 * einsum("ar,sb,cs,dc,rbad", inp.c_A_ar, inp.c_B_sb, inp.s_as, inp.s_sa, inp.v_rbas)
        -4 * einsum("ar,sb,cs,bc,ra", inp.c_A_ar, inp.c_B_sb, inp.s_as, inp.s_ba, inp.vB_ra)
        -4 * einsum("ar,sb,ca,rc,bs", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.vA_bs)
        -4 * einsum("ar,sb,ca,dc,rbds", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_rbrs)
        -2 * einsum(",ar,sb,rs,ba", inp.V_0_, inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba)
        -2 * einsum("ar,sb,rs,ca,bc", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.vA_bs)
        -2 * einsum("ar,sb,cs,da,rbcd", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.v_rbrs)
        -2 * einsum("ar,sb,cs,ba,rc", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.vB_rr)
        -2 * einsum("ar,sb,bc,rd,cdas", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_abas)
        +2 * einsum("ar,sb,rs,cd,dbac", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.v_abas)
        +2 * einsum("ar,sb,rs,bc,ca", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.vB_aa)
        +2 * einsum("ar,sb,ba,rc,cs", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.vA_bs)
        +2 * einsum("ar,sb,ba,cd,rdcs", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_rbrs)
        +4 * einsum("ar,sb,rs,bc,ceae", inp.c_A_ar, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.v_abab)
        +4 * einsum("ar,sb,ba,rc,dcds", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_abas)
        +4 * einsum("ar,sb,bc,ce,reas", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.v_rbas)
        +4 * einsum("ar,sb,cd,rc,dbas", inp.c_A_ar, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_abas)
    )


def compute_cb_v_p2_ca(inp: TheoryInputs):
    return (
        +4 * einsum("ra,bs,asrb", inp.c_A_ra, inp.c_B_bs, inp.v_asrb)
        -8 * einsum("ra,bs,sr,ab,cdcd", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.v_abab)
        -8 * einsum("ra,bs,cr,ac,eseb", inp.c_A_ra, inp.c_B_bs, inp.s_br, inp.s_ab, inp.v_asab)
        -8 * einsum("ra,bs,sc,cb,aere", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.v_abrb)
        -8 * einsum("ra,bs,cd,dc,asrb", inp.c_A_ra, inp.c_B_bs, inp.s_ba, inp.s_ab, inp.v_asrb)
        -4 * einsum("ra,bs,sr,cb,adcd", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_rb, inp.v_abrb)
        -4 * einsum("ra,bs,sr,ab,cc", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.vA_bb)
        -4 * einsum("ra,bs,sr,ab,cc", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.vB_aa)
        -4 * einsum("ra,bs,cr,ab,dsdc", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.v_asas)
        -4 * einsum("ra,bs,cr,dc,asdb", inp.c_A_ra, inp.c_B_bs, inp.s_br, inp.s_rb, inp.v_asrb)
        -4 * einsum("ra,bs,cr,ac,sb", inp.c_A_ra, inp.c_B_bs, inp.s_br, inp.s_ab, inp.vA_sb)
        -4 * einsum("ra,bs,sc,cb,ar", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.vB_ar)
        -4 * einsum("ra,bs,cd,db,asrc", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.v_asrs)
        -2 * einsum(",ra,bs,sr,ab", inp.V_0_, inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab)
        -2 * einsum("ra,bs,sr,cb,ac", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_rb, inp.vB_ar)
        -2 * einsum("ra,bs,cr,db,asdc", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_rb, inp.v_asrs)
        -2 * einsum("ra,bs,cr,ab,sc", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.vA_ss)
        -2 * einsum("ra,bs,sc,ad,cdrb", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.v_abrb)
        +2 * einsum("ra,bs,sr,cd,adcb", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_rb, inp.v_abrb)
        +2 * einsum("ra,bs,sr,ac,cb", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.vA_bb)
        +2 * einsum("ra,bs,sc,ab,cr", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.vB_ar)
        +2 * einsum("ra,bs,cd,ab,dsrc", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.v_asrs)
        +4 * einsum("ra,bs,sr,ac,dcdb", inp.c_A_ra, inp.c_B_bs, inp.s_sr, inp.s_ab, inp.v_abab)
        +4 * einsum("ra,bs,sc,ab,cere", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.v_abrb)
        +4 * einsum("ra,bs,sc,ce,aerb", inp.c_A_ra, inp.c_B_bs, inp.s_sa, inp.s_ab, inp.v_abrb)
        +4 * einsum("ra,bs,cd,ac,dsrb", inp.c_A_ra, inp.c_B_bs, inp.s_ba, inp.s_ab, inp.v_asrb)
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
        -4 * einsum("ar,rc,cbab", inp.c_A_ar, inp.c_A_ra, inp.v_abab)
        -2 * einsum("ar,rc,ca", inp.c_A_ar, inp.c_A_ra, inp.vB_aa)
        +2 * einsum(",ar,ra", inp.V_0_, inp.c_A_ar, inp.c_A_ra)
        +2 * einsum("ar,ca,rc", inp.c_A_ar, inp.c_A_ra, inp.vB_rr)
        +4 * einsum("ar,ra,bb", inp.c_A_ar, inp.c_A_ra, inp.vA_bb)
        +4 * einsum("ar,ra,cc", inp.c_A_ar, inp.c_A_ra, inp.vB_aa)
        +4 * einsum("ar,ca,rbcb", inp.c_A_ar, inp.c_A_ra, inp.v_rbrb)
        +8 * einsum("ar,ra,cbcb", inp.c_A_ar, inp.c_A_ra, inp.v_abab)
    )


def compute_ca_v_p2_ca(inp: TheoryDiagInputs):
    return (
        -16 * einsum("ar,ra,bc,cb,efef", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.v_abab)
        -8 * einsum("ar,ra,sc,cb,ebes", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.v_abas)
        -8 * einsum("ar,ra,bc,db,cfdf", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.v_abrb)
        -8 * einsum("ar,ra,bc,cb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vA_bb)
        -8 * einsum("ar,ra,bc,cb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_aa)
        -8 * einsum("ar,ca,bc,rb,efef", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.v_abab)
        -8 * einsum("ar,ca,bd,db,rfcf", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.v_rbrb)
        -8 * einsum("ar,cd,bc,db,rgag", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_ab, inp.v_rbab)
        -8 * einsum("ar,cd,ba,rb,dfcf", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.v_abrb)
        -4 * einsum(",ar,ra,bc,cb", inp.V_0_, inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab)
        -4 * einsum("ar,ra,sc,db,cbds", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_rb, inp.v_abrs)
        -4 * einsum("ar,ra,sc,cb,bs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.vA_bs)
        -4 * einsum("ar,ra,bc,db,cd", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.vB_ar)
        -4 * einsum("ar,ca,sc,rb,ebes", inp.c_A_ar, inp.c_A_ra, inp.s_sr, inp.s_rb, inp.v_abas)
        -4 * einsum("ar,ca,bc,rb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.vA_bb)
        -4 * einsum("ar,ca,bc,rb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.vB_aa)
        -4 * einsum("ar,ca,bc,eb,rfef", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.v_rbrb)
        -4 * einsum("ar,ca,sd,db,rbcs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.v_rbrs)
        -4 * einsum("ar,ca,bd,db,rc", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_rr)
        -4 * einsum("ar,rc,bd,cb,dgag", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.v_abab)
        -4 * einsum("ar,cd,sc,db,rbas", inp.c_A_ar, inp.c_A_ra, inp.s_sr, inp.s_ab, inp.v_rbas)
        -4 * einsum("ar,cd,bc,db,ra", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_ab, inp.vB_ra)
        -4 * einsum("ar,cd,sa,rb,dbcs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_rb, inp.v_abrs)
        -4 * einsum("ar,cd,ba,rb,dc", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.vB_ar)
        -2 * einsum(",ar,ca,bc,rb", inp.V_0_, inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb)
        -2 * einsum("ar,ca,sc,rb,bs", inp.c_A_ar, inp.c_A_ra, inp.s_sr, inp.s_rb, inp.vA_bs)
        -2 * einsum("ar,ca,sc,eb,rbes", inp.c_A_ar, inp.c_A_ra, inp.s_sr, inp.s_rb, inp.v_rbrs)
        -2 * einsum("ar,ca,bc,eb,re", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.vB_rr)
        -2 * einsum("ar,rc,sd,cb,dbas", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.v_abas)
        -2 * einsum("ar,rc,bd,cb,da", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_aa)
        +2 * einsum(",ar,rc,ba,cb", inp.V_0_, inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab)
        +2 * einsum("ar,ca,sd,rb,dbcs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_rb, inp.v_abrs)
        +2 * einsum("ar,ca,bd,rb,dc", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.vB_ar)
        +2 * einsum("ar,rc,sa,db,cbds", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_rb, inp.v_abrs)
        +2 * einsum("ar,rc,sa,cb,bs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.vA_bs)
        +2 * einsum("ar,rc,ba,db,cd", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.vB_ar)
        +2 * einsum("ar,cd,sc,rb,dbas", inp.c_A_ar, inp.c_A_ra, inp.s_sr, inp.s_rb, inp.v_abas)
        +2 * einsum("ar,cd,bc,rb,da", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.vB_aa)
        +2 * einsum("ar,cd,sa,db,rbcs", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.v_rbrs)
        +2 * einsum("ar,cd,ba,db,rc", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_rr)
        +4 * einsum("ar,ca,bd,rb,dfcf", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.v_abrb)
        +4 * einsum("ar,rc,sa,cb,ebes", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.v_abas)
        +4 * einsum("ar,rc,ba,db,cfdf", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_rb, inp.v_abrb)
        +4 * einsum("ar,rc,ba,cb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vA_bb)
        +4 * einsum("ar,rc,ba,cb,ee", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_aa)
        +4 * einsum("ar,rc,sd,db,cbas", inp.c_A_ar, inp.c_A_ra, inp.s_sa, inp.s_ab, inp.v_abas)
        +4 * einsum("ar,rc,bd,db,ca", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.vB_aa)
        +4 * einsum("ar,cd,bc,rb,dgag", inp.c_A_ar, inp.c_A_ra, inp.s_br, inp.s_rb, inp.v_abab)
        +4 * einsum("ar,cd,ba,db,rfcf", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.v_rbrb)
        +8 * einsum("ar,rc,ba,cb,efef", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.v_abab)
        +8 * einsum("ar,rc,bd,db,cgag", inp.c_A_ar, inp.c_A_ra, inp.s_ba, inp.s_ab, inp.v_abab)
    )


def compute_cb_p2_cb(inp: TheoryDiagInputs):
    return (
        -4 * einsum("bs,sb,ca,ac", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab)
        -2 * einsum("bs,cb,ac,sa", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa)
        +2 * einsum("bs,sc,ca,ab", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab)
    )


def compute_cb_v_cb(inp: TheoryDiagInputs):
    return (
        -4 * einsum("bs,sc,acab", inp.c_B_bs, inp.c_B_sb, inp.v_abab)
        -2 * einsum("bs,sc,cb", inp.c_B_bs, inp.c_B_sb, inp.vA_bb)
        +2 * einsum(",bs,sb", inp.V_0_, inp.c_B_bs, inp.c_B_sb)
        +2 * einsum("bs,cb,sc", inp.c_B_bs, inp.c_B_sb, inp.vA_ss)
        +4 * einsum("bs,sb,cc", inp.c_B_bs, inp.c_B_sb, inp.vA_bb)
        +4 * einsum("bs,sb,aa", inp.c_B_bs, inp.c_B_sb, inp.vB_aa)
        +4 * einsum("bs,cb,asac", inp.c_B_bs, inp.c_B_sb, inp.v_asas)
        +8 * einsum("bs,sb,acac", inp.c_B_bs, inp.c_B_sb, inp.v_abab)
    )


def compute_cb_v_p2_cb(inp: TheoryDiagInputs):
    return (
        -16 * einsum("bs,sb,ca,ac,efef", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.v_abab)
        -8 * einsum("bs,sb,ca,ad,edec", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.v_abas)
        -8 * einsum("bs,sb,ca,rc,aere", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_abrb)
        -8 * einsum("bs,sb,ca,ac,ee", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_bb)
        -8 * einsum("bs,sb,ca,ac,ee", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vB_aa)
        -8 * einsum("bs,cb,ac,sa,efef", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.v_abab)
        -8 * einsum("bs,cb,da,ad,fsfc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.v_asas)
        -8 * einsum("bs,cd,ac,da,gsgb", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_ba, inp.v_asab)
        -8 * einsum("bs,cd,sa,ab,edec", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.v_abas)
        -4 * einsum(",bs,sb,ca,ac", inp.V_0_, inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab)
        -4 * einsum("bs,sb,ca,rd,adrc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_rb, inp.v_abrs)
        -4 * einsum("bs,sb,ca,ad,dc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.vA_bs)
        -4 * einsum("bs,sb,ca,rc,ar", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.vB_ar)
        -4 * einsum("bs,cb,rc,sa,aere", inp.c_B_bs, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.v_abrb)
        -4 * einsum("bs,cb,ac,sa,ee", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.vA_bb)
        -4 * einsum("bs,cb,ac,sa,ee", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.vB_aa)
        -4 * einsum("bs,cb,ac,ea,fsfe", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.v_asas)
        -4 * einsum("bs,cb,da,rd,asrc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_asrs)
        -4 * einsum("bs,cb,da,ad,sc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_ss)
        -4 * einsum("bs,sc,ca,ae,fefb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.v_abab)
        -4 * einsum("bs,cd,rc,da,asrb", inp.c_B_bs, inp.c_B_sb, inp.s_rs, inp.s_ba, inp.v_asrb)
        -4 * einsum("bs,cd,ac,da,sb", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_ba, inp.vA_sb)
        -4 * einsum("bs,cd,sa,rb,adrc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_rb, inp.v_abrs)
        -4 * einsum("bs,cd,sa,ab,dc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.vA_bs)
        -2 * einsum(",bs,cb,ac,sa", inp.V_0_, inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa)
        -2 * einsum("bs,cb,rc,sa,ar", inp.c_B_bs, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.vB_ar)
        -2 * einsum("bs,cb,rc,ea,asre", inp.c_B_bs, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.v_asrs)
        -2 * einsum("bs,cb,ac,ea,se", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.vA_ss)
        -2 * einsum("bs,sc,ca,re,aerb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_abrb)
        -2 * einsum("bs,sc,ca,ae,eb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_bb)
        +2 * einsum(",bs,sc,ca,ab", inp.V_0_, inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab)
        +2 * einsum("bs,cb,sa,rd,adrc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_rb, inp.v_abrs)
        +2 * einsum("bs,cb,sa,ad,dc", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.vA_bs)
        +2 * einsum("bs,sc,da,rb,acrd", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_rb, inp.v_abrs)
        +2 * einsum("bs,sc,da,ab,cd", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.vA_bs)
        +2 * einsum("bs,sc,ca,rb,ar", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.vB_ar)
        +2 * einsum("bs,cd,rc,sa,adrb", inp.c_B_bs, inp.c_B_sb, inp.s_rs, inp.s_sa, inp.v_abrb)
        +2 * einsum("bs,cd,ac,sa,db", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.vA_bb)
        +2 * einsum("bs,cd,da,rb,asrc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_asrs)
        +2 * einsum("bs,cd,da,ab,sc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_ss)
        +4 * einsum("bs,cb,sa,ad,edec", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.v_abas)
        +4 * einsum("bs,sc,da,ab,eced", inp.c_B_bs, inp.c_B_sb, inp.s_sa, inp.s_ab, inp.v_abas)
        +4 * einsum("bs,sc,ca,rb,aere", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_abrb)
        +4 * einsum("bs,sc,ca,ab,ee", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_bb)
        +4 * einsum("bs,sc,ca,ab,ee", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vB_aa)
        +4 * einsum("bs,sc,da,rd,acrb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_rb, inp.v_abrb)
        +4 * einsum("bs,sc,da,ad,cb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.vA_bb)
        +4 * einsum("bs,cd,ac,sa,fdfb", inp.c_B_bs, inp.c_B_sb, inp.s_as, inp.s_sa, inp.v_abab)
        +4 * einsum("bs,cd,da,ab,fsfc", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.v_asas)
        +8 * einsum("bs,sc,ca,ab,efef", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.v_abab)
        +8 * einsum("bs,sc,da,ad,fcfb", inp.c_B_bs, inp.c_B_sb, inp.s_ba, inp.s_ab, inp.v_abab)
    )
