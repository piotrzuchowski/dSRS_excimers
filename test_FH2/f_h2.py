import psi4
import numpy as np


rhh_half = 1.448/2
psi4.set_memory(" 4 GB")
dimer=psi4.geometry(f"""
-1   1
 F  0  0  10
--
 0   1
 H  0  0   {rhh_half}
 H  0  0  -{rhh_half}
units bohr
no_reorient
symmetry c1
""")


dimer2=psi4.geometry(f"""
 0   2
 F  0  0  10
--
 0   1
 H  0  0   {rhh_half}
 H  0  0  -{rhh_half}
units bohr
no_reorient
symmetry c1
""")
psi4.set_options({
"reference": "rohf",
"basis" : "aug-cc-pvdz"
})

monomerA_singlet = dimer.extract_subsets(1,2)
monomerB = dimer.extract_subsets(2,1)
monomerA_doublet = dimer2.extract_subsets(1,2)



tstart = time.time()


rhfA_singlet, wfnA_singlet = psi4.energy('SCF', return_wfn = True, molecule = monomerA_singlet)
rhfA_doublet, wfnA_doublet = psi4.energy('SCF', return_wfn = True, molecule = monomerA_doublet)


num_electrons_s_A = wfnA_singlet.nalpha() + wfnA_singlet.nbeta()
Ca_A_d_psi4_mat = psi4.core.Matrix.from_array(wfnA_doublet.Ca())
Cb_A_d_psi4_mat = psi4.core.Matrix.from_array(wfnA_doublet.Cb())


print( Ca_A_d_psi4_mat )



num_electrons_A = wfnA_doublet.nalpha() + wfnA_doublet.nbeta()
# V_A = np.asarray(psi4.core.MintsHelper(wfnA.basisset()).ao_potential())
# print("RHF for monomer A finished in %.2f seconds." % (time.time() - tstart))
rhfB, wfnB = psi4.energy('SCF', return_wfn = True, molecule = monomerB)
V_B = np.asarray(psi4.core.MintsHelper(wfnB.basisset()).ao_potential())
print("RHF for monomer A finished in %.2f seconds." % (time.time() - tstart))

EnucA = dimer.extract_subsets(1,2).nuclear_repulsion_energy()
EnucB = dimer.extract_subsets(2,1).nuclear_repulsion_energy()
EnucAB = dimer.nuclear_repulsion_energy()


Enucint = EnucAB - EnucA - EnucB
