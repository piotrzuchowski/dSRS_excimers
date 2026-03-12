#!/usr/bin/env python3

from __future__ import annotations

import csv
import os
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
PYTHON = Path(os.environ.get("DSAPT_PYTHON", "/opt/anaconda3/envs/psi4_env/bin/python"))
RUNNER = REPO_ROOT / "dsapt" / "run_cis_saptdf.py"
XYZ_DIR = REPO_ROOT / "hcho_dimer"
LOG_ROOT = REPO_ROOT / "runs" / "hcho_dimer_aug-cc-pvtz_df"
CSV_OUT = REPO_ROOT / "hcho_dimer_aug-cc-pvtz_df_results.csv"
MD_OUT = REPO_ROOT / "hcho_dimer_aug-cc-pvtz_df_results.md"
NTHREADS = os.environ.get("DSAPT_NTHREADS", "8")


def _extract(pattern: str, text: str, name: str) -> float:
    match = re.search(pattern, text, flags=re.MULTILINE)
    if not match:
        raise RuntimeError(f"Could not find {name} in runner output.")
    return float(match.group(1))


def _extract_run_dir(text: str) -> str:
    match = re.search(r"^\[run_cis_saptdf\] Run directory: (.+)$", text, flags=re.MULTILINE)
    if not match:
        raise RuntimeError("Could not find run directory in runner output.")
    return match.group(1).strip()


def run_one(xyz_file: Path) -> dict[str, str]:
    cmd = [
        str(PYTHON),
        str(RUNNER),
        "--xyz",
        str(xyz_file),
        "--atoms-a",
        "4",
        "--basis",
        "aug-cc-pVTZ",
        "--ri-basis",
        "aug-cc-pVTZ-RI",
        "--units",
        "bohr",
        "--nthreads",
        NTHREADS,
        "--no-use-non-df",
        "--no-trace-contractions",
        "--global-scf-type",
        "df",
        "--log-root",
        str(LOG_ROOT),
    ]
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    output = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"Run failed for {xyz_file.name}\n{output}")

    angle = xyz_file.stem
    vp2_linked_df = _extract(r"VP2_linked_df\s*=\s*([+\-0-9.]+)\s+Eh", output, "VP2_linked_df")
    split_sm = _extract(
        r"Splitting \(root2 - root1\)\s*=\s*([+\-0-9.]+)\s+Eh",
        output,
        "supermolecular splitting",
    )
    split_s2 = _extract(r"S\^2 split\s*=\s*([+\-0-9.]+)\s+Eh", output, "S^2 split")
    delta_split = _extract(
        r"S\^2 - supermolecular\s*=\s*([+\-0-9.]+)\s+Eh",
        output,
        "S^2 - supermolecular",
    )
    run_dir = _extract_run_dir(output)

    return {
        "angle_deg": angle,
        "vp2_linked_df_eh": f"{vp2_linked_df:.10f}",
        "split_supermol_eh": f"{split_sm:.10f}",
        "split_s2_eh": f"{split_s2:.10f}",
        "delta_split_eh": f"{delta_split:.10f}",
        "run_dir": run_dir,
    }


def write_csv(rows: list[dict[str, str]]) -> None:
    with CSV_OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "angle_deg",
                "vp2_linked_df_eh",
                "split_supermol_eh",
                "split_s2_eh",
                "delta_split_eh",
                "run_dir",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, str]]) -> None:
    lines = [
        "# HCHO dimer DF results",
        "",
        "| angle (deg) | VP2_linked_df (Eh) | supermolecular split (Eh) | S^2 split (Eh) | S^2 - supermolecular (Eh) | run directory |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['angle_deg']} | {row['vp2_linked_df_eh']} | {row['split_supermol_eh']} | "
            f"{row['split_s2_eh']} | {row['delta_split_eh']} | {row['run_dir']} |"
        )
    lines.append("")
    MD_OUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    if not PYTHON.exists():
        raise FileNotFoundError(f"Psi4 interpreter not found: {PYTHON}")

    xyz_files = sorted(XYZ_DIR.glob("*.xyz"))
    if not xyz_files:
        raise FileNotFoundError(f"No XYZ files found in {XYZ_DIR}")

    rows: list[dict[str, str]] = []
    for xyz_file in xyz_files:
        print(f"[hcho-batch] Running {xyz_file.name}", flush=True)
        row = run_one(xyz_file)
        rows.append(row)
        print(
            f"[hcho-batch] {xyz_file.name}: split_sm={row['split_supermol_eh']} Eh, "
            f"split_s2={row['split_s2_eh']} Eh",
            flush=True,
        )

    write_csv(rows)
    write_markdown(rows)
    print(f"[hcho-batch] Wrote {CSV_OUT}", flush=True)
    print(f"[hcho-batch] Wrote {MD_OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
