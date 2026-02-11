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

def compute(ab, ac, ad, ae, bs, c_01_bs, c_01_sb, ca, cb, cd, cf, da, de, dg, ea, ec, ed, ef, fb, fd, fe, gb, s_ab, s_as, s_ba, s_sa, sa, sb, sc, sf, sg):
    return (
        +einsum("bs,sc,ca,ef,fb,ae", c_01_bs, c_01_sb, s_ba, s_ba, s_ab, s_ab)
        +einsum("bs,sc,da,cf,ab,fd", c_01_bs, c_01_sb, s_ba, s_ba, s_ab, s_ab)
        +4 * einsum("bs,sb,ca,de,ac,ed", c_01_bs, c_01_sb, s_ba, s_ba, s_ab, s_ab)
        +4 * einsum("bs,cb,ac,sa,ef,fe", c_01_bs, c_01_sb, s_as, s_sa, s_ba, s_ab)
        +4 * einsum("bs,cd,ac,da,sg,gb", c_01_bs, c_01_sb, s_as, s_ba, s_sa, s_ab)
        -2 * einsum("bs,sb,ca,de,ec,ad", c_01_bs, c_01_sb, s_ba, s_ba, s_ab, s_ab)
        -2 * einsum("bs,cb,ac,ea,sf,fe", c_01_bs, c_01_sb, s_as, s_ba, s_sa, s_ab)
        -2 * einsum("bs,sc,ca,ef,ab,fe", c_01_bs, c_01_sb, s_ba, s_ba, s_ab, s_ab)
        -2 * einsum("bs,sc,da,cf,fb,ad", c_01_bs, c_01_sb, s_ba, s_ba, s_ab, s_ab)
        -2 * einsum("bs,cd,ac,sa,dg,gb", c_01_bs, c_01_sb, s_as, s_sa, s_ba, s_ab)
    )
