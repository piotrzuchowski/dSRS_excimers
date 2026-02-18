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

def compute(ab, ac, bs, c_01_bs, c_10_ra, cd, cr, db, dc, ra, s_ab, s_ba, s_br, s_sa, s_sr, sd, sr):
    return (
        +4 * einsum("bs,ra,sr,cd,ab,dc", c_01_bs, c_10_ra, s_sr, s_ba, s_ab, s_ab)
        +4 * einsum("bs,ra,cr,sd,db,ac", c_01_bs, c_10_ra, s_br, s_sa, s_ab, s_ab)
        -2 * einsum("bs,ra,sr,cd,db,ac", c_01_bs, c_10_ra, s_sr, s_ba, s_ab, s_ab)
        -2 * einsum("bs,ra,cr,sd,ab,dc", c_01_bs, c_10_ra, s_br, s_sa, s_ab, s_ab)
    )
