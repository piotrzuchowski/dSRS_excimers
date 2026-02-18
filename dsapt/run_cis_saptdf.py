#!/usr/bin/env python3
"""
Run df_cis_dsapt.py from a JSON input file.

Usage:
    run_cis_saptdf.py input.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Input JSON must be an object at top level.")
    return data


def _require(data: dict, key: str):
    if key not in data:
        raise ValueError(f"Missing required input field '{key}'.")
    return data[key]


def _geometry_block(geometry: str, units: str, enforce_c1: bool) -> str:
    text = geometry.strip() + "\n"
    if not re.search(r"^\s*units\s+\w+", text, flags=re.IGNORECASE | re.MULTILINE):
        text = f"units {units}\n{text}"
    if enforce_c1 and not re.search(
        r"^\s*symmetry\s+\w+", text, flags=re.IGNORECASE | re.MULTILINE
    ):
        text = text + "symmetry c1\n"
    return text


def _configure_and_run(config: dict):
    from . import df_cis_dsapt as app

    geometry = str(_require(config, "geometry"))
    units = str(config.get("units", "angstrom"))
    basis = str(_require(config, "basis"))
    ri_basis = str(config.get("ri_basis", config.get("df_basis", ""))).strip()
    if not ri_basis:
        raise ValueError("Missing required input field 'ri_basis' (or alias 'df_basis').")

    app.BASIS_PRIMARY = basis
    app.BASIS_DF = ri_basis
    app.SCRATCH_DIR = str(
        config.get(
            "scratch_dir",
            os.environ.get("PSI_SCRATCH", os.path.join(os.getcwd(), "psi4_scratch")),
        )
    )

    if "df_ints_io" in config:
        app.DF_INTS_IO = config["df_ints_io"]

    if "use_non_df" in config:
        app.USE_NON_DF = bool(config["use_non_df"])

    if "trace_contractions" in config:
        app.TRACE_CONTRACTIONS = bool(config["trace_contractions"])
    if "trace_contractions_min_ms" in config:
        app.TRACE_CONTRACTIONS_MIN_MS = float(config["trace_contractions_min_ms"])
    if "trace_contractions_show_expr" in config:
        app.TRACE_CONTRACTIONS_SHOW_EXPR = bool(config["trace_contractions_show_expr"])

    # Keep trace flags synchronized with theory modules.
    app.tdf.TRACE_EINSUM = app.TRACE_CONTRACTIONS
    app.tdf.TRACE_EINSUM_MIN_MS = app.TRACE_CONTRACTIONS_MIN_MS
    app.tdf.TRACE_EINSUM_SHOW_EXPR = app.TRACE_CONTRACTIONS_SHOW_EXPR
    app.tndf.TRACE_EINSUM = app.TRACE_CONTRACTIONS
    app.tndf.TRACE_EINSUM_MIN_MS = app.TRACE_CONTRACTIONS_MIN_MS
    app.tndf.TRACE_EINSUM_SHOW_EXPR = app.TRACE_CONTRACTIONS_SHOW_EXPR

    if hasattr(app, "TDDFT_REFERENCE") and "td_reference" in config:
        app.TDDFT_REFERENCE = str(config["td_reference"])
    if hasattr(app, "TDDFT_FUNCTIONAL") and "td_functional" in config:
        app.TDDFT_FUNCTIONAL = str(config["td_functional"])
    if hasattr(app, "TDDFT_SCF_TYPE") and "td_scf_type" in config:
        app.TDDFT_SCF_TYPE = str(config["td_scf_type"])
    if hasattr(app, "TD_USE_TDA") and "td_use_tda" in config:
        app.TD_USE_TDA = bool(config["td_use_tda"])

    memory = str(config.get("memory", "20 GB"))
    nthreads = int(config.get("nthreads", 8))
    output_file = str(config.get("psi_output_file", "output.dat"))
    global_scf_type = str(config.get("global_scf_type", "pk"))
    global_reference = str(config.get("global_reference", "rhf"))

    geom_text = _geometry_block(
        geometry=geometry,
        units=units,
        enforce_c1=bool(config.get("force_c1", True)),
    )

    def setup_psi4_override():
        app.psi4.set_memory(memory)
        app.psi4.core.set_num_threads(nthreads)
        app.psi4.core.set_output_file(output_file, False)
        os.makedirs(app.SCRATCH_DIR, exist_ok=True)
        app.psi4.core.IOManager.shared_object().set_default_path(app.SCRATCH_DIR)
        app.psi4.set_options(
            {
                "basis": app.BASIS_PRIMARY,
                "e_convergence": 1e-8,
                "d_convergence": 1e-8,
                "scf_type": global_scf_type,
                "reference": global_reference,
                "df_basis_scf": app.BASIS_DF,
                "df_basis_sapt": app.BASIS_DF,
            }
        )
        if app.DF_INTS_IO is not None:
            app.psi4.set_options({"df_ints_io": app.DF_INTS_IO})

    def build_dimer_override():
        mol = app.psi4.geometry(geom_text)
        if bool(config.get("force_c1", True)):
            mol.reset_point_group("c1")
        mol.update_geometry()
        return mol

    app.setup_psi4 = setup_psi4_override
    app.build_dimer = build_dimer_override

    if "disk_limit_gb" in config:
        limit = float(config["disk_limit_gb"])
        _orig_check = app.check_disk_budget

        def check_disk_budget_override(mol, limit_gb=10.0):
            return _orig_check(mol, limit_gb=limit)

        app.check_disk_budget = check_disk_budget_override

    app.main()


def main():
    parser = argparse.ArgumentParser(
        description="Run df_cis_dsapt with JSON input (geometry, units, basis, ri_basis)."
    )
    parser.add_argument("input_file", help="Path to JSON input file.")
    args = parser.parse_args()

    input_path = Path(args.input_file).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    config = _load_json(input_path)
    _configure_and_run(config)


if __name__ == "__main__":
    main()
