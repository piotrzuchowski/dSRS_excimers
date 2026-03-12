# D-SAPT Package

This repository is now organized as a Python package (`dsapt`) with a minimal set of programs needed for the dSRS/SAPT workflows you requested.

## Key Programs

- `dsapt/sapt_degenerate_fixed.py`  
  Orbital implementation for dSRS up to `S^4` terms.  
  Slow path, uses full ERI tensor in memory.

- `run_cis_saptdf.py`  
  Main running program for larger calculations (JSON input-driven CLI).

- `dsapt/df_cis_dsapt.py`  
  Density-fitted implementation up to `S^2` terms.

## Kept Supporting Code

Only the Python files required to run the three key programs were retained, plus:

- `dsapt/helper_SAPT_DF_pyscf.py` (kept for future migration/testing with PySCF backend)

All other non-required Python scripts were removed.

## Package Layout

- `dsapt/` package: implementations and routines
- `run_cis_saptdf.py`: executable wrapper script
- `pyproject.toml`: packaging metadata
- `ROUTINES.md`: routine-by-routine summary

## Installation

Editable install:

```bash
pip install -e .
```

After install, console command is available:

```bash
run_cis_saptdf input.json
```

Compatibility alias is also available:

```bash
run_cis_dsaptdf input.json
```

You can also run directly from repo root:

```bash
./run_cis_saptdf.py input.json
./run_cis_dsaptdf.py input.json
```

## JSON Input for `run_cis_saptdf`

Required fields:

- `geometry` (string)
- `basis` (string)
- `ri_basis` (string, alias: `df_basis`)

Optional fields:

- `units` (default: `angstrom`)
- `memory`, `nthreads`, `scratch_dir`, `psi_output_file`
- `td_reference`, `td_functional`, `td_scf_type`, `td_use_tda`
- `trace_contractions`, `trace_contractions_min_ms`, `trace_contractions_show_expr`
- `use_non_df`, `df_ints_io`, `disk_limit_gb`

Example:

```json
{
  "geometry": "O 0 0 0\nH 0 0 1\nH 0 1 0\n--\nO 3 0 0\nH 3 0 1\nH 3 1 0\nsymmetry c1",
  "units": "angstrom",
  "basis": "aug-cc-pVDZ",
  "ri_basis": "aug-cc-pVTZ-RI"
}
```

## Direct XYZ Input

You can also skip JSON and run directly from an XYZ file, provided the atoms are ordered as:

1. fragment A atoms first
2. fragment B atoms second

Example for the water dimer (`3` atoms in fragment A, `3` in fragment B):

```bash
run_cis_saptdf --xyz H2O-excimer/H2O_H2O_0.xyz --atoms-a 3 --basis aug-cc-pVDZ --ri-basis aug-cc-pVTZ-RI --units bohr
```

Notes:

- `--atoms-a` is required in XYZ mode.
- `--atoms-b` is optional; if omitted, it is inferred from the remaining atoms.
- The driver inserts the Psi4 fragment separator `--` automatically.
- `symmetry c1` is enforced by default, matching the current JSON workflow.
- Each run now creates a dated directory under `./runs/YYYY-MM-DD/run_HHMMSS/` by default.
- That directory contains `run.log`, `psi4_output.dat`, `input_config.json`, and the run scratch directory.
- Use `--log-root PATH` to place dated run directories somewhere else.

## HCHO Dimer Scan

The repository also includes an HCHO dimer scan input set in [hcho_dimer](/Users/piotrzuchowski/develop/D-SAPT/hcho_dimer) and a batch runner:

```bash
DSAPT_PYTHON=/path/to/python DSAPT_NTHREADS=8 python run_hcho_dimer_batch.py
```

The batch script:

- runs every `hcho_dimer/*.xyz` geometry
- uses fragment split `4 + 4`
- assumes bohr units
- uses `aug-cc-pVTZ` with `aug-cc-pVTZ-RI`
- forces the DF path with global SCF type `df`
- writes per-run logs under `runs/hcho_dimer_aug-cc-pvtz_df/`
- writes summary tables to `hcho_dimer_aug-cc-pvtz_df_results.csv` and `hcho_dimer_aug-cc-pvtz_df_results.md`
