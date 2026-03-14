#!/usr/bin/env python3
"""
Run df_cis_dsapt.py from a JSON input file.

Usage:
    run_cis_saptdf.py input.json
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import importlib
import json
import os
import re
import sys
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


def _read_xyz_atoms(path: Path) -> list[tuple[str, str, str, str]]:
    with path.open("r", encoding="utf-8") as f:
        lines = [line.rstrip() for line in f]

    if len(lines) < 2:
        raise ValueError(f"XYZ file is too short: {path}")

    try:
        natoms = int(lines[0].strip())
    except ValueError as exc:
        raise ValueError(f"First line of XYZ file must be atom count: {path}") from exc

    atom_lines = [line for line in lines[2:] if line.strip()]
    if len(atom_lines) != natoms:
        raise ValueError(
            f"XYZ atom count mismatch in {path}: header says {natoms}, found {len(atom_lines)} atom lines."
        )

    atoms: list[tuple[str, str, str, str]] = []
    for idx, line in enumerate(atom_lines, start=1):
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"Invalid XYZ atom line {idx} in {path}: '{line}'")
        atoms.append((fields[0], fields[1], fields[2], fields[3]))
    return atoms


def _config_from_xyz_args(args: argparse.Namespace) -> dict:
    xyz_path = Path(args.xyz_file).expanduser().resolve()
    if not xyz_path.exists():
        raise FileNotFoundError(f"XYZ file not found: {xyz_path}")

    atoms = _read_xyz_atoms(xyz_path)
    natoms = len(atoms)
    atoms_a = args.atoms_a
    atoms_b = args.atoms_b if args.atoms_b is not None else natoms - atoms_a

    if atoms_a <= 0 or atoms_b <= 0:
        raise ValueError("Fragment atom counts must both be positive.")
    if atoms_a + atoms_b != natoms:
        raise ValueError(
            f"Fragment atom counts do not match XYZ atom count: atoms_a + atoms_b = {atoms_a + atoms_b}, XYZ has {natoms} atoms."
        )

    frag_a = atoms[:atoms_a]
    frag_b = atoms[atoms_a:]
    geom_lines = [f"{sym}  {x}  {y}  {z}" for sym, x, y, z in frag_a]
    geom_lines.append("--")
    geom_lines.extend(f"{sym}  {x}  {y}  {z}" for sym, x, y, z in frag_b)
    geom_lines.append("symmetry c1")

    config = {
        "geometry": "\n".join(geom_lines),
        "units": args.units,
        "basis": args.basis,
        "ri_basis": args.ri_basis,
        "memory": args.memory,
        "nthreads": args.nthreads,
        "td_reference": args.td_reference,
        "td_functional": args.td_functional,
        "td_scf_type": args.td_scf_type,
        "td_use_tda": args.td_use_tda,
        "force_c1": not args.no_force_c1,
    }
    if args.scratch_dir is not None:
        config["scratch_dir"] = args.scratch_dir
    if args.psi_output_file is not None:
        config["psi_output_file"] = args.psi_output_file
    if args.global_scf_type is not None:
        config["global_scf_type"] = args.global_scf_type
    if args.global_reference is not None:
        config["global_reference"] = args.global_reference
    if args.log_root is not None:
        config["log_root"] = args.log_root
    if args.use_non_df is not None:
        config["use_non_df"] = args.use_non_df
    if args.trace_contractions is not None:
        config["trace_contractions"] = args.trace_contractions
    if args.block_model is not None:
        config["block_model"] = args.block_model
    return config


def _prepare_run_logging(config: dict) -> tuple[dict, Path]:
    now = dt.datetime.now()
    log_root = Path(config.get("log_root", "runs")).expanduser().resolve()
    day_dir = log_root / now.strftime("%Y-%m-%d")
    run_dir = day_dir / now.strftime("run_%H%M%S")
    suffix = 1
    while run_dir.exists():
        suffix += 1
        run_dir = day_dir / f"{now.strftime('run_%H%M%S')}_{suffix:02d}"
    run_dir.mkdir(parents=True, exist_ok=False)

    config = dict(config)
    config.setdefault("psi_output_file", str(run_dir / "psi4_output.dat"))
    config.setdefault("scratch_dir", str(run_dir / "scratch"))
    config["run_dir"] = str(run_dir)
    config["console_log_file"] = str(run_dir / "run.log")

    with (run_dir / "input_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")

    return config, run_dir


class _TeeStream:
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for stream in self._streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self._streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self._streams)


@contextlib.contextmanager
def _tee_console(log_path: Path):
    with log_path.open("a", encoding="utf-8") as log_file:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = _TeeStream(old_stdout, log_file)
        sys.stderr = _TeeStream(old_stderr, log_file)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = old_stdout
            sys.stderr = old_stderr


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
    if __package__:
        from . import df_cis_dsapt as app
    else:
        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        app = importlib.import_module("dsapt.df_cis_dsapt")

    config, run_dir = _prepare_run_logging(config)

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
    if "block_model" in config and hasattr(app, "BLOCK_MODEL"):
        app.BLOCK_MODEL = str(config["block_model"]).strip().lower()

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

    with _tee_console(Path(config["console_log_file"])):
        print(f"[run_cis_saptdf] Run directory: {run_dir}", flush=True)
        print(f"[run_cis_saptdf] Psi4 output: {config['psi_output_file']}", flush=True)
        app.main()


def main():
    parser = argparse.ArgumentParser(
        description="Run df_cis_dsapt from JSON input or directly from an XYZ dimer file."
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        help="Path to JSON input file.",
    )
    parser.add_argument(
        "--xyz",
        dest="xyz_file",
        help="Path to an XYZ file with fragment A atoms first, then fragment B atoms.",
    )
    parser.add_argument(
        "--atoms-a",
        type=int,
        help="Number of atoms belonging to fragment A in the XYZ file.",
    )
    parser.add_argument(
        "--atoms-b",
        type=int,
        help="Number of atoms belonging to fragment B in the XYZ file. Defaults to remaining atoms.",
    )
    parser.add_argument("--basis", help="Primary orbital basis for XYZ mode.")
    parser.add_argument("--ri-basis", help="RI/DF basis for XYZ mode.")
    parser.add_argument("--units", default="angstrom", help="Geometry units for XYZ mode.")
    parser.add_argument("--memory", default="20 GB", help="Psi4 memory setting.")
    parser.add_argument("--nthreads", type=int, default=8, help="Number of Psi4 threads.")
    parser.add_argument("--td-reference", default="rks", help="TD reference for monomer calculations.")
    parser.add_argument("--td-functional", default="wb97x", help="TD functional for monomer calculations.")
    parser.add_argument("--td-scf-type", default="df", help="SCF type for monomer TD calculations.")
    parser.add_argument(
        "--td-use-tda",
        dest="td_use_tda",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable TDA for monomer excited-state calculations.",
    )
    parser.add_argument(
        "--log-root",
        help="Root directory for dated run logs. Default: ./runs",
    )
    parser.add_argument(
        "--use-non-df",
        dest="use_non_df",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable the non-DF helper and term-comparison path.",
    )
    parser.add_argument(
        "--trace-contractions",
        dest="trace_contractions",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable traced tensor contraction logging.",
    )
    parser.add_argument(
        "--block-model",
        choices=["s2", "no-p2"],
        help="2x2 model for diagonalization: full S^2 blocks or a no-P2 model with S=I and H=V.",
    )
    parser.add_argument("--scratch-dir", help="Psi4 scratch directory.")
    parser.add_argument("--psi-output-file", help="Psi4 output file path.")
    parser.add_argument("--global-scf-type", help="Global Psi4 SCF type override.")
    parser.add_argument("--global-reference", help="Global Psi4 reference override.")
    parser.add_argument(
        "--no-force-c1",
        action="store_true",
        help="Do not force symmetry c1 if the input geometry omits symmetry.",
    )
    args = parser.parse_args()

    if bool(args.input_file) == bool(args.xyz_file):
        parser.error("Provide exactly one input source: positional JSON input_file or --xyz.")

    if args.xyz_file:
        missing = []
        if args.atoms_a is None:
            missing.append("--atoms-a")
        if args.basis is None:
            missing.append("--basis")
        if args.ri_basis is None:
            missing.append("--ri-basis")
        if missing:
            parser.error(f"XYZ mode requires: {', '.join(missing)}")
        config = _config_from_xyz_args(args)
    else:
        input_path = Path(args.input_file).expanduser().resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")
        config = _load_json(input_path)

    _configure_and_run(config)


if __name__ == "__main__":
    main()
