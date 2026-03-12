# ROUTINES

`run_cis_saptdf.py`:
- `main`: thin CLI wrapper, calls `dsapt.run_cis_saptdf.main`.

`run_cis_dsaptdf.py`:
- `main`: compatibility CLI alias, calls `dsapt.run_cis_saptdf.main`.

`dsapt/run_cis_saptdf.py`:
- `_load_json`: load and validate JSON input object.
- `_require`: fetch required key with clear error if missing.
- `_read_xyz_atoms`: parse a simple XYZ file into atom records.
- `_config_from_xyz_args`: build the runtime config directly from XYZ CLI arguments.
- `_prepare_run_logging`: create a dated run directory and persist the resolved config.
- `_tee_console`: mirror console output into the per-run log file.
- `_geometry_block`: normalize geometry text (`units`, optional `symmetry c1`).
- `_configure_and_run`: apply JSON config to `df_cis_dsapt` globals and launch run.
- `main`: CLI parser for either `run_cis_saptdf.py input.json` or direct XYZ mode.

`dsapt/df_cis_dsapt.py`:
- `setup_psi4`: global Psi4 setup (memory/threads/options/scratch).
- `build_dimer`: construct dimer molecule.
- `log_step`, `timed`: lightweight progress/timing helpers.
- `estimate_df_peak_disk_gb`, `estimate_non_df_peak_disk_gb`, `check_disk_budget`: disk estimate and safety checks.
- `_to_numpy`: convert Psi4 objects to NumPy arrays.
- `find_td_evec_key`, `find_td_energy_key`, `get_td_excitation_energy`, `get_cis_amplitudes_from_tda`: TD-SCF variable extraction.
- `build_monomers`: create DCBS monomers.
- `run_cis_for_monomer`: monomer TD-SCF/TDA run and amplitude extraction.
- `run_supermolecular_tda`: dimer TD-SCF/TDA roots.
- `build_df_inputs_from_sapt`: build DF tensor input bundles for theory routines.
- `build_non_df_diag_inputs`, `build_non_df_inputs`: build non-DF input bundles for term comparisons.
- `compare_term`: print nDF vs DF term difference.
- `solve_generalized_eigen_symm`, `diagonalize_cis_blocks`: generalized EVP solve for 2x2 CIS blocks.
- `print_table`: formatted table printer.
- `compute_ground_e1`: non-DF ground-state E1 components.
- `main`: full DF CIS-dSAPT run driver (diagnostics, blocks, diagonalization, split comparison).

`dsapt/sapt_degenerate_fixed.py`:
- `setup_psi4`, `build_dimer`: base Psi4 setup and dimer construction.
- `_to_numpy`, `find_td_evec_key`, `find_td_energy_key`, `get_td_excitation_energy`, `get_cis_amplitudes_from_tda`: TD data extraction utilities.
- `build_monomers`, `run_cis_for_monomer`, `run_supermolecular_tda`, `unit_cis_from_virtual`: monomer/dimer excitation setup utilities.
- `build_cis_theory_inputs`, `build_cis_diag_inputs`: theory input packers.
- `solve_generalized_eigen_symm`, `diagonalize_cis_blocks`, `print_table`: block EVP and reporting tools.
- `compute_ground_e1`: SAPT0 E1 (Elst10 + Exch10) evaluation.
- `main`: dSRS prototype driver, includes S^2/S^4 assembly and splitting analysis.

`dsapt/helper_SAPT.py`:
- `helper_SAPT.__init__`: Psi4 RHF monomer build, ERI tensor build, orbital partitioning.
- `helper_SAPT.v`: on-the-fly MO ERI transformation.
- `helper_SAPT.s`: MO overlap block.
- `helper_SAPT.eps`: orbital energies by space.
- `helper_SAPT.potential`: monomer potential block in MO basis.
- `helper_SAPT.vt`: effective `V~` block (ERI + one-electron + nuclear part).
- `helper_SAPT.chf`: CPHF solver for response amplitudes.
- `helper_SAPT.compute_sapt_JK`: JK-builder contractions in AO algorithm mode.
- `helper_SAPT.chain_dot`: chained matrix product helper.
- `sapt_timer`: start/stop timing helper class.
- `sapt_printer`: print energy in mH and kcal/mol.

`dsapt/helper_SAPT_DF.py`:
- `psi4_energy`: typed wrapper over `psi4.energy`.
- `helper_SAPT.__init__`: DF variant initialization (monomers, orbitals, DF tensors, JK, cached AO matrices).
- `helper_SAPT.df_ints`: transformed DF 3-index tensors in MO blocks.
- `helper_SAPT.s`, `helper_SAPT.eps`, `helper_SAPT.potential`: overlap/energies/potentials by MO block.
- `helper_SAPT.cpscf`: coupled-perturbed HF/KS solver with optional induction energy.
- `helper_SAPT.chain_dot`: chained matrix product helper.
- `helper_SAPT.transform_ao_to_mo`: AO->MO transform for 2-index tensors.
- `helper_SAPT.compute_jk`: JK generation utility for supplied coefficient blocks.

`dsapt/helper_SAPT_DF_pyscf.py` (future backend):
- `_clean_symbol_from_text`, `_psi4_charge_mult`, `_psi4_mol_to_pyscf_atoms`: Psi4->PySCF geometry conversion helpers.
- `_build_mol`: build PySCF molecule.
- `_metric_weighted_qpq`: build metric-weighted DF `Qpq` tensor.
- `helper_SAPT.__init__`: PySCF-backed SAPT helper initialization with API compatibility.
- `helper_SAPT._run_scf`: RHF/RKS SCF driver (density-fitted).
- `helper_SAPT.df_ints`, `s`, `eps`, `potential`: API-compatible tensor blocks.
- `helper_SAPT.transform_ao_to_mo`: AO->MO transform.
- `helper_SAPT.compute_jk`: JK utility from PySCF.
- `helper_SAPT.cpscf`: placeholder (not implemented).

`dsapt/df_e1_df.py`:
- `einsum`: unified opt_einsum/np.einsum wrapper.
- `_require_q`: required DF tensor presence checker.
- `build_df_q_tensors`: build requested DF `Q` tensors (or use helper-provided tensors).
- `compute_exch10_abba_df`: DF approximation for the `abba` exchange diagnostic term.
- `compute_vp2_linked_df`: linked DF part of `<V P2>` diagnostic.

`dsapt/theory_combined.py`:
- `TheoryInputs`, `TheoryDiagInputs`: dataclasses holding non-DF tensors for off-diagonal/diagonal blocks.
- `einsum`: traced einsum wrapper.
- `compute_ca_p2_cb`, `compute_cb_p2_ca`: P2 overlap-like couplings (off-diagonal).
- `compute_ca_v_cb`, `compute_cb_v_ca`: V couplings (off-diagonal).
- `compute_ca_v_p2_cb`, `compute_cb_v_p2_ca`: V(1+P2)-style off-diagonal couplings.
- `compute_ca_vp2_only_cb`, `compute_cb_vp2_only_ca`: VP2-only off-diagonal extractions.
- `compute_ca_p2_ca`, `compute_cb_p2_cb`: diagonal P2 contributions.
- `compute_ca_v_ca`, `compute_cb_v_cb`: diagonal V contributions.
- `compute_ca_v_p2_ca`, `compute_cb_v_p2_cb`: diagonal VP2 contributions.

`dsapt/theory_combined_DF.py`:
- `TheoryInputs`, `TheoryDiagInputs`: dataclasses for DF tensor inputs.
- `einsum`: traced einsum wrapper.
- DF analogues of non-DF theory routines:
  - off-diagonal: `compute_ca_p2_cb`, `compute_cb_p2_ca`, `compute_ca_v_cb`, `compute_cb_v_ca`,
    `compute_ca_v_p2_cb`, `compute_cb_v_p2_ca`, `compute_ca_vp2_only_cb`, `compute_cb_vp2_only_ca`
  - diagonal: `compute_ca_p2_ca`, `compute_cb_p2_cb`, `compute_ca_v_ca`, `compute_cb_v_cb`,
    `compute_ca_v_p2_ca`, `compute_cb_v_p2_cb`

`dsapt/theory_combined_P4.py`:
- imports and registers all symbolic `P4` term routines.
- `_is_placeholder`: identify placeholder arguments.
- `required_inputs`: list tensor names required by one/all terms.
- `_call_term`: dispatch one named term routine.
- `compute_all`: evaluate all P4 terms and useful symmetric sums.
- `compute`: alias to `compute_all`.

`dsapt/theory_combined_P4_adapter.py`:
- `_p4_tensor_map`: map dSAPT input dataclass fields to symbolic P4 routine names.
- `_term`: traced call wrapper for one named P4 term.
- public adapters:
  - `compute_ca_p4_cb`, `compute_cb_p4_ca`
  - `compute_ca_v_p4_cb`, `compute_cb_v_p4_ca`
  - `compute_ca_p4_ca`, `compute_cb_p4_cb`
  - `compute_ca_v_p4_ca`, `compute_cb_v_p4_cb`

`dsapt/theory_C01_P4_C01.py`:
- `einsum`: local einsum wrapper.
- `compute`: symbolic generated routine for `C01_P4_C01`.

`dsapt/theory_C01_P4_C10.py`:
- `einsum`: local einsum wrapper.
- `compute`: symbolic generated routine for `C01_P4_C10`.

`dsapt/theory_C01_V_P4_C01.py`:
- `einsum`: local einsum wrapper.
- `compute`: symbolic generated routine for `C01_V_P4_C01`.

`dsapt/theory_C01_V_P4_C10.py`:
- `einsum`: local einsum wrapper.
- `compute`: symbolic generated routine for `C01_V_P4_C10`.

`dsapt/theory_C10_P4_C01.py`:
- `einsum`: local einsum wrapper.
- `compute`: symbolic generated routine for `C10_P4_C01`.

`dsapt/theory_C10_P4_C10.py`:
- `einsum`: local einsum wrapper.
- `compute`: symbolic generated routine for `C10_P4_C10`.

`dsapt/theory_C10_V_P4_C01.py`:
- `einsum`: local einsum wrapper.
- `compute`: symbolic generated routine for `C10_V_P4_C01`.

`dsapt/theory_C10_V_P4_C10.py`:
- `einsum`: local einsum wrapper.
- `compute`: symbolic generated routine for `C10_V_P4_C10`.
