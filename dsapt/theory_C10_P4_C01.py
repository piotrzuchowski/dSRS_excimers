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

def compute(ar, ba, bc, bd, c_01_sb, c_10_ar, ca, cd, cs, da, dc, rd, rs, s_ab, s_as, s_ba, s_rb, s_rs, sb):
    return (
        +4 * einsum("sb,ar,rs,ba,cd,dc", c_01_sb, c_10_ar, s_rs, s_ba, s_ba, s_ab)
        +4 * einsum("sb,ar,cs,da,bc,rd", c_01_sb, c_10_ar, s_as, s_ba, s_ba, s_rb)
        -2 * einsum("sb,ar,rs,ca,bd,dc", c_01_sb, c_10_ar, s_rs, s_ba, s_ba, s_ab)
        -2 * einsum("sb,ar,cs,ba,dc,rd", c_01_sb, c_10_ar, s_as, s_ba, s_ba, s_rb)
    )
