import inspect

try:
    from theory_C01_P4_C01 import compute as compute_C01_P4_C01
    from theory_C01_P4_C10 import compute as compute_C01_P4_C10
    from theory_C01_V_P4_C01 import compute as compute_C01_V_P4_C01
    from theory_C01_V_P4_C10 import compute as compute_C01_V_P4_C10
    from theory_C10_P4_C01 import compute as compute_C10_P4_C01
    from theory_C10_P4_C10 import compute as compute_C10_P4_C10
    from theory_C10_V_P4_C01 import compute as compute_C10_V_P4_C01
    from theory_C10_V_P4_C10 import compute as compute_C10_V_P4_C10
except ModuleNotFoundError:
    from .theory_C01_P4_C01 import compute as compute_C01_P4_C01
    from .theory_C01_P4_C10 import compute as compute_C01_P4_C10
    from .theory_C01_V_P4_C01 import compute as compute_C01_V_P4_C01
    from .theory_C01_V_P4_C10 import compute as compute_C01_V_P4_C10
    from .theory_C10_P4_C01 import compute as compute_C10_P4_C01
    from .theory_C10_P4_C10 import compute as compute_C10_P4_C10
    from .theory_C10_V_P4_C01 import compute as compute_C10_V_P4_C01
    from .theory_C10_V_P4_C10 import compute as compute_C10_V_P4_C10


ROUTINES = {
    "C10_V_P4_C10": compute_C10_V_P4_C10,
    "C01_V_P4_C01": compute_C01_V_P4_C01,
    "C10_V_P4_C01": compute_C10_V_P4_C01,
    "C01_V_P4_C10": compute_C01_V_P4_C10,
    "C10_P4_C10": compute_C10_P4_C10,
    "C01_P4_C01": compute_C01_P4_C01,
    "C10_P4_C01": compute_C10_P4_C01,
    "C01_P4_C10": compute_C01_P4_C10,
}

ROUTINE_PARAMS = {
    term: tuple(inspect.signature(func).parameters)
    for term, func in ROUTINES.items()
}


def _is_placeholder(name):
    return "_" not in name and not name.startswith("Q")


def required_inputs(term=None, include_placeholders=False):
    if term is not None and term not in ROUTINES:
        raise KeyError(f"Unknown term '{term}'")

    terms = [term] if term is not None else ROUTINES.keys()
    params = set()
    for current in terms:
        params.update(ROUTINE_PARAMS[current])

    if include_placeholders:
        return sorted(params)

    return sorted(param for param in params if not _is_placeholder(param))


def _call_term(term, **tensors):
    func = ROUTINES[term]
    params = ROUTINE_PARAMS[term]

    kwargs = {}
    missing = []
    for name in params:
        if name in tensors:
            kwargs[name] = tensors[name]
        elif _is_placeholder(name):
            kwargs[name] = None
        else:
            missing.append(name)

    if missing:
        raise KeyError(
            f"Missing tensors for {term}: {', '.join(sorted(missing))}"
        )

    return func(**kwargs)


def compute_all(**tensors):
    results = {term: _call_term(term, **tensors) for term in ROUTINES}

    # Symmetric off-diagonal combinations are often useful in CIS-SAPT.
    results["V_P4_offdiag_sum"] = (
        results["C10_V_P4_C01"] + results["C01_V_P4_C10"]
    )
    results["P4_offdiag_sum"] = (
        results["C10_P4_C01"] + results["C01_P4_C10"]
    )

    return results


def compute(**tensors):
    return compute_all(**tensors)
