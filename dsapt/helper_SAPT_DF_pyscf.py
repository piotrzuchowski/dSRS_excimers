"""
PySCF-backed alternative to helper_SAPT_DF.py.

This module provides a class named `helper_SAPT` with the subset of API used by
the current DF CIS-SAPT workflow:
  - attributes: ndocc_A/B, nsocc_A/B, Co_A/B, Cv_A/B, nuc_rep, vt_nuc_rep
  - methods: df_ints(), s(), potential(), eps(), transform_ao_to_mo()

Design goal:
  - preserve calling style from helper_SAPT_DF.py
  - avoid Psi4 for SCF/integrals by using PySCF

Input support:
  1) Psi4 dimer molecule object (recommended for drop-in migration)
  2) dict-based geometry specification (see class docstring)
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import opt_einsum as oe

from pyscf import df, dft, gto, scf

try:
    import psi4  # optional, only for converting Psi4 molecule input

    _HAS_PSI4 = True
except Exception:  # pragma: no cover - optional dependency
    psi4 = None
    _HAS_PSI4 = False


_Z_TO_SYMBOL = [
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
]
_KNOWN_SYMBOLS = set(_Z_TO_SYMBOL[1:])


def _clean_symbol_from_text(text: str | None) -> str | None:
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None

    upper = s.upper()
    if upper.startswith("GH(") or upper.startswith("GHOST("):
        m = re.search(r"\(([^)]+)\)", s)
        if m:
            s = m.group(1)
    s = s.replace("GHOST-", "").replace("Ghost-", "").replace("ghost-", "")
    s = s.lstrip("@")

    m = re.search(r"[A-Za-z]{1,2}", s)
    if not m:
        return None
    cand = m.group(0).title()
    if cand in _KNOWN_SYMBOLS:
        return cand
    return None


def _psi4_charge_mult(mol: Any) -> tuple[int, int]:
    charge = 0
    multiplicity = 1
    if hasattr(mol, "molecular_charge"):
        charge = int(round(float(mol.molecular_charge())))
    if hasattr(mol, "multiplicity"):
        multiplicity = int(mol.multiplicity())
    return charge, multiplicity


def _psi4_mol_to_pyscf_atoms(mol: Any) -> list[tuple[str, tuple[float, float, float]]]:
    nat = int(mol.natom())
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for i in range(nat):
        z = int(round(float(mol.Z(i))))
        x = float(mol.x(i))
        y = float(mol.y(i))
        zc = float(mol.z(i))

        sym_raw = None
        for name in ("fsymbol", "symbol", "label"):
            if hasattr(mol, name):
                try:
                    sym_raw = getattr(mol, name)(i)
                    break
                except Exception:
                    pass

        elem = _clean_symbol_from_text(sym_raw)
        if elem is None and z > 0 and z < len(_Z_TO_SYMBOL):
            elem = _Z_TO_SYMBOL[z]
        if elem is None:
            raise ValueError(
                f"Could not infer element symbol for atom {i} (Z={z}, raw={sym_raw!r})."
            )

        # PySCF ghost-label format.
        label = f"Ghost-{elem}" if z == 0 else elem
        atoms.append((label, (x, y, zc)))
    return atoms


def _build_mol(
    atoms: Any,
    basis: str,
    charge: int = 0,
    multiplicity: int = 1,
    unit: str = "Bohr",
    verbose: int = 0,
) -> gto.Mole:
    spin = multiplicity - 1
    mol = gto.Mole()
    mol.atom = atoms
    mol.basis = basis
    mol.unit = unit
    mol.charge = charge
    mol.spin = spin
    mol.verbose = verbose
    mol.build()
    return mol


def _metric_weighted_qpq(mol: gto.Mole, auxbasis: str, metric_tol: float = 1.0e-12) -> np.ndarray:
    auxmol = df.addons.make_auxmol(mol, auxbasis=auxbasis)
    nao = mol.nao_nr()
    naux = auxmol.nao_nr()

    pqP = df.incore.aux_e2(mol, auxmol, intor="int3c2e", aosym="s1")
    # Expected shape (nao*nao, naux)
    if pqP.ndim != 2:
        raise ValueError(f"Unexpected aux_e2 rank: {pqP.ndim}")
    if pqP.shape[0] == nao * nao and pqP.shape[1] == naux:
        Ppq = pqP.reshape(nao, nao, naux).transpose(2, 0, 1)
    elif pqP.shape[1] == nao * nao and pqP.shape[0] == naux:
        Ppq = pqP.reshape(naux, nao, nao)
    else:
        raise ValueError(
            f"Unexpected aux_e2 shape {pqP.shape}; expected {(nao * nao, naux)} or {(naux, nao * nao)}"
        )

    metric = auxmol.intor("int2c2e")
    evals, evecs = np.linalg.eigh(metric)
    keep = evals > metric_tol
    if not np.any(keep):
        raise ValueError("All DF metric eigenvalues dropped by threshold.")
    inv_sqrt = evecs[:, keep] * (1.0 / np.sqrt(evals[keep]))
    metric_mhalf = inv_sqrt @ inv_sqrt.T
    return oe.contract("PQ,Qpq->Ppq", metric_mhalf, Ppq)


class helper_SAPT(object):
    """
    PySCF variant of helper_SAPT_DF helper.

    Parameters
    ----------
    dimer
      Either:
      1) Psi4 dimer molecule (two fragments), or
      2) dict with keys:
         - "dimer": PySCF atom specification for full dimer
         - "monomerA": PySCF atom specification for monomer A in DCBS (with ghost B)
         - "monomerB": PySCF atom specification for monomer B in DCBS (with ghost A)
         Optional keys:
         - "charge_dimer", "mult_dimer", "charge_A", "mult_A", "charge_B", "mult_B"

    kwargs
      - basis (str): orbital basis (required unless inferable from Psi4 globals)
      - df_basis_sapt / df_basis_scf / auxbasis (str): auxiliary DF basis
      - functional (str): for RKS reference (default "pbe0")
      - unit (str): "Bohr" or "Angstrom" for dict input (default "Bohr")
      - verbose (int): PySCF verbosity (default 0)
      - conv_tol (float): SCF convergence threshold (default 1e-9)
      - max_cycle (int): SCF max cycles (default 100)
    """

    def __init__(self, dimer, reference: str = "RHF", memory: int = 8, **kwargs):
        self.is_density_fitted = True
        self.memory = memory
        self.reference = reference.upper()
        if self.reference not in ("RHF", "RKS"):
            raise ValueError(f"Unsupported reference '{reference}'. Supported: RHF, RKS.")

        functional = kwargs.get("functional", "pbe0")
        basis = kwargs.get("basis")
        auxbasis = (
            kwargs.get("auxbasis")
            or kwargs.get("df_basis_sapt")
            or kwargs.get("df_basis_scf")
        )
        unit = kwargs.get("unit", "Bohr")
        verbose = int(kwargs.get("verbose", 0))
        conv_tol = float(kwargs.get("conv_tol", 1.0e-9))
        max_cycle = int(kwargs.get("max_cycle", 100))

        if isinstance(dimer, dict):
            if basis is None:
                raise ValueError("For dict input, keyword 'basis' is required.")
            atoms_d = dimer["dimer"]
            atoms_a = dimer["monomerA"]
            atoms_b = dimer["monomerB"]
            charge_d = int(dimer.get("charge_dimer", 0))
            mult_d = int(dimer.get("mult_dimer", 1))
            charge_a = int(dimer.get("charge_A", 0))
            mult_a = int(dimer.get("mult_A", 1))
            charge_b = int(dimer.get("charge_B", 0))
            mult_b = int(dimer.get("mult_B", 1))

            self.mol_dimer = _build_mol(atoms_d, basis, charge_d, mult_d, unit=unit, verbose=verbose)
            self.molA = _build_mol(atoms_a, basis, charge_a, mult_a, unit=unit, verbose=verbose)
            self.molB = _build_mol(atoms_b, basis, charge_b, mult_b, unit=unit, verbose=verbose)

        elif _HAS_PSI4 and hasattr(dimer, "extract_subsets") and hasattr(dimer, "natom"):
            if basis is None:
                try:
                    basis = psi4.core.get_global_option("BASIS")
                except Exception as exc:
                    raise ValueError("Could not infer basis from Psi4 globals; pass basis=...") from exc
            if not auxbasis:
                try:
                    auxbasis = psi4.core.get_global_option("DF_BASIS_SAPT")
                    if not auxbasis:
                        auxbasis = psi4.core.get_option("SCF", "DF_BASIS_SCF")
                except Exception:
                    auxbasis = None

            monomerA_psi = dimer.extract_subsets(1, 2)
            monomerB_psi = dimer.extract_subsets(2, 1)
            atoms_d = _psi4_mol_to_pyscf_atoms(dimer)
            atoms_a = _psi4_mol_to_pyscf_atoms(monomerA_psi)
            atoms_b = _psi4_mol_to_pyscf_atoms(monomerB_psi)
            charge_d, mult_d = _psi4_charge_mult(dimer)
            charge_a, mult_a = _psi4_charge_mult(monomerA_psi)
            charge_b, mult_b = _psi4_charge_mult(monomerB_psi)

            # Psi4 core coordinates are in bohr.
            self.mol_dimer = _build_mol(atoms_d, basis, charge_d, mult_d, unit="Bohr", verbose=verbose)
            self.molA = _build_mol(atoms_a, basis, charge_a, mult_a, unit="Bohr", verbose=verbose)
            self.molB = _build_mol(atoms_b, basis, charge_b, mult_b, unit="Bohr", verbose=verbose)

        else:
            raise ValueError(
                "Unsupported dimer input. Provide a Psi4 molecule or dict geometry specification."
            )

        self.df_basis = auxbasis or basis

        # Monomer SCF in DCBS basis.
        self.mfA = self._run_scf(self.molA, functional, conv_tol, max_cycle)
        self.mfB = self._run_scf(self.molB, functional, conv_tol, max_cycle)

        self.C_A = np.asarray(self.mfA.mo_coeff)
        self.C_B = np.asarray(self.mfB.mo_coeff)
        self.eps_A = np.asarray(self.mfA.mo_energy)
        self.eps_B = np.asarray(self.mfB.mo_energy)

        self.nmo = self.C_A.shape[1]
        self.ndocc_A = int(np.count_nonzero(np.asarray(self.mfA.mo_occ) > 1.0e-8))
        self.ndocc_B = int(np.count_nonzero(np.asarray(self.mfB.mo_occ) > 1.0e-8))
        self.nsocc_A = 0
        self.nsocc_B = 0
        self.nvirt_A = self.nmo - self.ndocc_A
        self.nvirt_B = self.nmo - self.ndocc_B

        occA = self.ndocc_A
        occB = self.ndocc_B
        self.Co_A = self.C_A[:, :occA]
        self.Cv_A = self.C_A[:, occA:]
        self.Co_B = self.C_B[:, :occB]
        self.Cv_B = self.C_B[:, occB:]

        # AO one-electron matrices in shared DCBS AO basis.
        self.S = np.asarray(self.molA.intor("int1e_ovlp"))
        self.V_A = np.asarray(self.molA.intor("int1e_nuc"))
        self.V_B = np.asarray(self.molB.intor("int1e_nuc"))

        self.nuc_rep_A = float(self.molA.energy_nuc())
        self.nuc_rep_B = float(self.molB.energy_nuc())
        self.nuc_rep = float(self.mol_dimer.energy_nuc() - self.nuc_rep_A - self.nuc_rep_B)
        self.vt_nuc_rep = self.nuc_rep / (
            (2 * self.ndocc_A + self.nsocc_A) * (2 * self.ndocc_B + self.nsocc_B)
        )

        self.slices = {
            "a": slice(0, occA),
            "r": slice(occA, None),
            "b": slice(0, occB),
            "s": slice(occB, None),
            # aliases used by some codepaths
            "i": slice(0, occA),
            "j": slice(0, occB),
        }
        self.orbitals = {
            "a": self.Co_A,
            "r": self.Cv_A,
            "b": self.Co_B,
            "s": self.Cv_B,
            "i": self.Co_A,
            "j": self.Co_B,
        }
        self.sizes = {
            "a": self.ndocc_A,
            "r": self.nvirt_A,
            "b": self.ndocc_B,
            "s": self.nvirt_B,
            "i": self.ndocc_A,
            "j": self.ndocc_B,
        }

        # Metric-weighted DF 3-index tensor in AO basis.
        self.Qpq = _metric_weighted_qpq(self.mol_dimer, self.df_basis)
        if self.Qpq.shape[1] != self.C_A.shape[0]:
            # Fallback for unusual AO ordering mismatches.
            self.Qpq = _metric_weighted_qpq(self.molA, self.df_basis)

        # Frequently used transformed matrices.
        self.S_AB = oe.contract("ui,vj,uv->ij", self.C_A, self.C_B, self.S)
        self.V_A_BB = oe.contract("ui,vj,uv->ij", self.C_B, self.C_B, self.V_A)
        self.V_A_AB = oe.contract("ui,vj,uv->ij", self.C_A, self.C_B, self.V_A)
        self.V_B_AA = oe.contract("ui,vj,uv->ij", self.C_A, self.C_A, self.V_B)
        self.V_B_AB = oe.contract("ui,vj,uv->ij", self.C_A, self.C_B, self.V_B)

        # AO J/K over occupied spaces (used by cpscf-like workflows).
        self.J_A, self.K_A = self.compute_jk(self.Co_A, self.Co_A)
        self.J_B, self.K_B = self.compute_jk(self.Co_B, self.Co_B)

    def _run_scf(self, mol: gto.Mole, functional: str, conv_tol: float, max_cycle: int):
        if self.reference == "RHF":
            mf = scf.RHF(mol)
        else:
            mf = dft.RKS(mol)
            mf.xc = functional
        mf.conv_tol = conv_tol
        mf.max_cycle = max_cycle
        mf = mf.density_fit(auxbasis=self.df_basis)
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f"{self.reference} SCF did not converge for molecule with {mol.natm} atoms.")
        return mf

    def df_ints(self, string: str) -> np.ndarray:
        if len(string) != 2:
            raise ValueError(f"df_ints: string '{string}' does not have 2 elements.")
        p = self.orbitals[string[0]]
        q = self.orbitals[string[1]]
        return np.array(oe.contract("Qpq,pi,qj->Qij", self.Qpq, p, q))

    def s(self, string: str) -> np.ndarray:
        if len(string) != 2:
            raise ValueError(f"s: string '{string}' does not have 2 elements.")
        for alpha in "ijab":
            if (alpha in string) and (self.sizes.get(alpha, 0) == 0):
                return np.zeros((1, 1))
        return self.orbitals[string[0]].T @ self.S @ self.orbitals[string[1]]

    def eps(self, string: str, dim: int = 1) -> np.ndarray:
        if len(string) != 1:
            raise ValueError(f"eps: string '{string}' does not have 1 element.")
        shape = (-1,) + tuple([1] * (dim - 1))
        if string in ("i", "a", "r"):
            return self.eps_A[self.slices[string]].reshape(shape)
        if string in ("j", "b", "s"):
            return self.eps_B[self.slices[string]].reshape(shape)
        raise ValueError(f"Unknown orbital type in eps: {string}")

    def potential(self, string: str, side: str) -> np.ndarray:
        if len(string) != 2:
            raise ValueError(f"potential: string '{string}' does not have 2 elements.")
        if side == "A":
            return self.orbitals[string[0]].T @ self.V_A @ self.orbitals[string[1]]
        if side == "B":
            return self.orbitals[string[0]].T @ self.V_B @ self.orbitals[string[1]]
        raise ValueError(f"potential side must be 'A' or 'B', not {side}")

    def transform_ao_to_mo(self, x: np.ndarray, string: str) -> np.ndarray:
        if len(string) != 2:
            raise ValueError(f"transform_ao_to_mo: string '{string}' does not have 2 elements.")
        return self.orbitals[string[0]].T @ x @ self.orbitals[string[1]]

    def compute_jk(self, Cleft, Cright, tensor=None):
        return_single = False
        if not isinstance(Cleft, (list, tuple)):
            Cleft = [Cleft]
            return_single = True
        if not isinstance(Cright, (list, tuple)):
            Cright = [Cright]
            return_single = True
        if (tensor is not None) and (not isinstance(tensor, (list, tuple))):
            tensor = [tensor]
            return_single = True

        if len(Cleft) != len(Cright):
            raise ValueError("Cleft list is not the same length as Cright list")

        J_list = []
        K_list = []
        z = np.zeros((self.nmo, self.nmo))
        for num, (Cl, Cr) in enumerate(zip(Cleft, Cright)):
            if Cl.shape[1] == 0 or Cr.shape[1] == 0:
                J_list.append(z.copy())
                K_list.append(z.copy())
                continue

            if tensor is not None:
                t = tensor[num]
                if Cl.shape[1] < Cr.shape[1]:
                    Cl = Cl @ t
                else:
                    Cr = Cr @ t.T

            dm = Cl @ Cr.T
            vj, vk = scf.hf.get_jk(self.mol_dimer, dm, hermi=0)
            J_list.append(np.asarray(vj))
            K_list.append(np.asarray(vk))

        if return_single:
            return J_list[0], K_list[0]
        return J_list, K_list

    def cpscf(self, monomer, ind=False, **kwargs):
        raise NotImplementedError(
            "cpscf is not implemented in helper_SAPT_DF_pyscf. "
            "Current DF CIS-SAPT workflow does not call this method."
        )
