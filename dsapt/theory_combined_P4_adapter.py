import time

from . import theory_combined_P4 as p4

TRACE_P4_TERMS = False
TRACE_P4_MIN_MS = 0.0
SHOW_P4_PROGRESS = False
_TRACE_P4_COUNTER = 0


def _p4_tensor_map(inp):
    d = vars(inp)
    return {
        "V_0_": d["V_0_"],
        "c_01_bs": d["c_B_bs"],
        "c_01_sb": d["c_B_sb"],
        "c_10_ar": d["c_A_ar"],
        "c_10_ra": d["c_A_ra"],
        "s_ab": d["s_ab"],
        "s_as": d["s_as"],
        "s_ba": d["s_ba"],
        "s_br": d["s_br"],
        "s_rb": d["s_rb"],
        "s_rs": d["s_rs"],
        "s_sa": d["s_sa"],
        "s_sr": d["s_sr"],
        "vA_bb": d["vA_bb"],
        "vA_bs": d["vA_bs"],
        "vA_sb": d["vA_sb"],
        "vA_ss": d["vA_ss"],
        "vB_aa": d["vB_aa"],
        "vB_ar": d["vB_ar"],
        "vB_ra": d["vB_ra"],
        "vB_rr": d["vB_rr"],
        "v_abab": d["v_abab"],
        "v_abas": d["v_abas"],
        "v_abrb": d["v_abrb"],
        "v_abrs": d["v_abrs"],
        "v_asab": d["v_asab"],
        "v_asas": d["v_asas"],
        "v_asrb": d["v_asrb"],
        "v_asrs": d["v_asrs"],
        "v_rbab": d["v_rbab"],
        "v_rbas": d["v_rbas"],
        "v_rbrb": d["v_rbrb"],
        "v_rbrs": d["v_rbrs"],
    }


def _term(term, inp):
    if not TRACE_P4_TERMS and not SHOW_P4_PROGRESS:
        return p4._call_term(term, **_p4_tensor_map(inp))

    global _TRACE_P4_COUNTER
    _TRACE_P4_COUNTER += 1
    tag = f"[theory_combined_P4] #{_TRACE_P4_COUNTER:04d} {term}"
    if SHOW_P4_PROGRESS:
        print(f"{tag} start", flush=True)

    t0 = time.perf_counter()
    out = p4._call_term(term, **_p4_tensor_map(inp))
    dt_ms = (time.perf_counter() - t0) * 1000.0

    if SHOW_P4_PROGRESS or dt_ms >= TRACE_P4_MIN_MS:
        print(f"{tag} done in {dt_ms:.1f} ms", flush=True)
    return out


def compute_ca_p4_cb(inp):
    return _term("C10_P4_C01", inp)


def compute_cb_p4_ca(inp):
    return _term("C01_P4_C10", inp)


def compute_ca_v_p4_cb(inp):
    return _term("C10_V_P4_C01", inp)


def compute_cb_v_p4_ca(inp):
    return _term("C01_V_P4_C10", inp)


def compute_ca_p4_ca(inp):
    return _term("C10_P4_C10", inp)


def compute_ca_v_p4_ca(inp):
    return _term("C10_V_P4_C10", inp)


def compute_cb_p4_cb(inp):
    return _term("C01_P4_C01", inp)


def compute_cb_v_p4_cb(inp):
    return _term("C01_V_P4_C01", inp)
