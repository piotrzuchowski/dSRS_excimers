import psi4


def scf_for_degenerate(dimer_start, dimer_aux = None):
    psi4.set_options({
        "reference": "rohf",
        "basis" : "aug-cc-pvdz"
    })



    base_wfn = psi4.core.Wavefunction.build(monomerA, psi4.core.get_global_option('BASIS'))
    wfn_ref_obj = psi4.driver.scf_wavefunction_factory('SCF', ref_wfn=base_wfn, reference= "ROHF")
    CA_a = wfnA.Ca()
    CA_b = wfnA.Cb()

    Ca_psi4_mat = psi4.core.Matrix.from_array(CA_a)
    Cb_psi4_mat = psi4.core.Matrix.from_array(CA_b)
# print('GUESS are extracted...')
    wfn_ref_obj.guess_Ca(Ca_psi4_mat)
    wfn_ref_obj.guess_Cb(Cb_psi4_mat)
    wfn_ref_obj.initialize()
    wfn_ref_obj.iterations()
    wfn_ref_obj.save_density_and_energy()

    return wfn_ref_obj


