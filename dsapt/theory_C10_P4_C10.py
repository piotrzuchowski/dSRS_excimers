import numpy as np

try:
    import opt_einsum as oe
except Exception:
    oe = None

USE_OPTEINSUM = True
EINSUM_OPTIMIZE = "greedy"


def einsum(expr, *args):
    if USE_OPTEINSUM and oe is not None:
        return oe.contract(expr, *args, optimize=EINSUM_OPTIMIZE)
    return np.einsum(expr, *args)

def compute(ar, bc, be, c_10_ar, c_10_ra, ca, cb, cd, da, db, de, df, eb, ed, ef, fa, fb, fe, ra, rb, rc, re, rf, s_ab, s_ba, s_br, s_rb):
    return (
        +2 * einsum("ar,rc,da,be,cb,ed", c_10_ar, c_10_ra, s_ba, s_ba, s_ab, s_ab)
        +4 * einsum("ar,ra,bc,de,cb,ed", c_10_ar, c_10_ra, s_ba, s_ba, s_ab, s_ab)
        +4 * einsum("ar,ca,bc,ef,rb,fe", c_10_ar, c_10_ra, s_br, s_ba, s_rb, s_ab)
        +4 * einsum("ar,cd,bc,fa,db,rf", c_10_ar, c_10_ra, s_br, s_ba, s_ab, s_rb)
        -2 * einsum("ar,ra,bc,de,eb,cd", c_10_ar, c_10_ra, s_ba, s_ba, s_ab, s_ab)
        -2 * einsum("ar,ca,bc,ef,fb,re", c_10_ar, c_10_ra, s_br, s_ba, s_ab, s_rb)
        -2 * einsum("ar,cd,bc,fa,rb,df", c_10_ar, c_10_ra, s_br, s_ba, s_rb, s_ab)
        -4 * einsum("ar,rc,da,be,eb,cd", c_10_ar, c_10_ra, s_ba, s_ba, s_ab, s_ab)
    )
