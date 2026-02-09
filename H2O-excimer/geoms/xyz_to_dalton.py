#!/usr/bin/env python3
"""
xyz_to_dalton_mol.py

Convert a multi-XYZ file (concatenated XYZ blocks) into Dalton .mol files.

Expected XYZ block format:

2
BH (comment, name taken as first token)
B   0.0 0.0 0.0
H   0.0 0.0 1.2
2
BF ...
B ...
F ...

Dalton mol output format (example):
BASIS aug-cc-pVDZ
HF
polarizability
Bohr     Atomtypes=2
Charge=1.0   Atoms=2
H   ...
H   ...
Charge=8.0   Atoms=1
O   ...

example usage:
python3 xyz_to_dalton_mol.py geometries.xyz --basis aug-cc-pVDZ

"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple

# Atomic numbers (1..118). Extend/modify if needed.
PERIODIC_Z: Dict[str, int] = {
    "H": 1,  "He": 2,
    "Li": 3, "Be": 4, "B": 5,  "C": 6,  "N": 7,  "O": 8,  "F": 9,  "Ne": 10,
    "Na": 11,"Mg": 12,"Al": 13,"Si": 14,"P": 15, "S": 16, "Cl": 17,"Ar": 18,
    "K": 19, "Ca": 20,"Sc": 21,"Ti": 22,"V": 23, "Cr": 24,"Mn": 25,"Fe": 26,
    "Co": 27,"Ni": 28,"Cu": 29,"Zn": 30,"Ga": 31,"Ge": 32,"As": 33,"Se": 34,
    "Br": 35,"Kr": 36,
    "Rb": 37,"Sr": 38,"Y": 39, "Zr": 40,"Nb": 41,"Mo": 42,"Tc": 43,"Ru": 44,
    "Rh": 45,"Pd": 46,"Ag": 47,"Cd": 48,"In": 49,"Sn": 50,"Sb": 51,"Te": 52,
    "I": 53, "Xe": 54,
    "Cs": 55,"Ba": 56,"La": 57,"Ce": 58,"Pr": 59,"Nd": 60,"Pm": 61,"Sm": 62,
    "Eu": 63,"Gd": 64,"Tb": 65,"Dy": 66,"Ho": 67,"Er": 68,"Tm": 69,"Yb": 70,
    "Lu": 71,"Hf": 72,"Ta": 73,"W": 74, "Re": 75,"Os": 76,"Ir": 77,"Pt": 78,
    "Au": 79,"Hg": 80,"Tl": 81,"Pb": 82,"Bi": 83,"Po": 84,"At": 85,"Rn": 86,
    "Fr": 87,"Ra": 88,"Ac": 89,"Th": 90,"Pa": 91,"U": 92, "Np": 93,"Pu": 94,
    "Am": 95,"Cm": 96,"Bk": 97,"Cf": 98,"Es": 99,"Fm": 100,"Md": 101,"No": 102,
    "Lr": 103,"Rf": 104,"Db": 105,"Sg": 106,"Bh": 107,"Hs": 108,"Mt": 109,
    "Ds": 110,"Rg": 111,"Cn": 112,"Nh": 113,"Fl": 114,"Mc": 115,"Lv": 116,
    "Ts": 117,"Og": 118
}

@dataclass
class Atom:
    sym: str
    x: float
    y: float
    z: float

@dataclass
class XYZMol:
    name: str
    comment: str
    atoms: List[Atom]

def sanitize_name(name: str) -> str:
    # Keep it filesystem-friendly
    safe = []
    for ch in name.strip():
        if ch.isalnum() or ch in ("-", "_", "."):
            safe.append(ch)
        else:
            safe.append("_")
    out = "".join(safe)
    return out or "molecule"

def parse_multixyz(path: Path) -> List[XYZMol]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    i = 0
    mols: List[XYZMol] = []

    def next_nonempty(idx: int) -> int:
        while idx < len(lines) and lines[idx].strip() == "":
            idx += 1
        return idx

    while True:
        i = next_nonempty(i)
        if i >= len(lines):
            break

        # natoms
        try:
            natoms = int(lines[i].strip())
        except ValueError as e:
            raise ValueError(f"Expected number of atoms at line {i+1}, got: {lines[i]!r}") from e
        i += 1

        if i >= len(lines):
            raise ValueError("Unexpected end of file after natoms line.")

        comment = lines[i].rstrip("\n")
        name = comment.strip().split()[0] if comment.strip() else f"mol{len(mols)+1}"
        i += 1

        atoms: List[Atom] = []
        for k in range(natoms):
            if i >= len(lines):
                raise ValueError(f"Unexpected end of file while reading atoms for {name}.")
            parts = lines[i].split()
            if len(parts) < 4:
                raise ValueError(f"Bad атом line {i+1}: {lines[i]!r}")
            sym = parts[0]
            if sym not in PERIODIC_Z:
                raise ValueError(f"Unknown element symbol {sym!r} at line {i+1}. Add it to PERIODIC_Z.")
            x, y, z = map(float, parts[1:4])
            atoms.append(Atom(sym=sym, x=x, y=y, z=z))
            i += 1

        mols.append(XYZMol(name=name, comment=comment, atoms=atoms))

    return mols

def write_dalton_mol(mol: XYZMol, outpath: Path, basis: str, method: str, property_line: str) -> None:
    # group atoms by element
    groups: Dict[str, List[Atom]] = {}
    for a in mol.atoms:
        groups.setdefault(a.sym, []).append(a)

    # order groups by atomic number (H, then heavier) for nice, consistent blocks
    elems_sorted = sorted(groups.keys(), key=lambda s: PERIODIC_Z[s])

    atomtypes = len(elems_sorted)

    with outpath.open("w", encoding="utf-8") as f:
        f.write(f"BASIS {basis}\n")
        f.write(f"{method}\n")
        f.write(f"{property_line}\n")
        f.write(f"Bohr     Atomtypes={atomtypes}\n")

        for sym in elems_sorted:
            Z = PERIODIC_Z[sym]
            atoms = groups[sym]
            f.write(f"Charge={Z}.0   Atoms={len(atoms)}\n")
            for a in atoms:
                # Match the general style you showed: 10 decimals
                f.write(f"{sym:<2}  {a.x: .10f}  {a.y: .10f}  {a.z: .10f}\n".replace(" -0.", "-0.").replace(" 0.", " 0."))
                # The replace is just to avoid some ugly spaces around -0.000..., purely cosmetic.

def main() -> None:
    ap = argparse.ArgumentParser(description="Convert multi-XYZ file to Dalton .mol files (one per geometry).")
    ap.add_argument("xyz", type=Path, help="Input multi-XYZ file")
    ap.add_argument("--basis", required=True, help="Dalton BASIS line, e.g. aug-cc-pVDZ")
    ap.add_argument("--outdir", type=Path, default=Path("molfiles"), help="Output directory (default: molfiles/)")
    ap.add_argument("--method", default="HF", help="Method line in molfile (default: HF)")
    ap.add_argument("--property", default="polarizability", help="Property line (default: polarizability)")
    ap.add_argument("--suffix", default=".mol", help="Output file suffix (default: .mol)")
    args = ap.parse_args()

    mols = parse_multixyz(args.xyz)
    args.outdir.mkdir(parents=True, exist_ok=True)

    for mol in mols:
        fname = sanitize_name(mol.name) + args.suffix
        outpath = args.outdir / fname
        write_dalton_mol(mol, outpath, basis=args.basis, method=args.method, property_line=args.property)

    print(f"Wrote {len(mols)} Dalton molfile(s) to: {args.outdir}")

if __name__ == "__main__":
    main()

