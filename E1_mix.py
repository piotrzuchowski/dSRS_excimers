#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Sep  3 09:02:40 2023

@author: piotrzuchowski
""" 


import psi4
import numpy as np
from psi4.driver.procrouting.sapt import *
from scipy.linalg import qr




    no_h2 = psi4.geometry(f"""
N  {xN}   0  {zN}+bigR/2
O  {xO}   0  zO+bigR/2
--
H1   {xH    {yH}    zH-bigR/2
H2  -{xH}  -{yH}   -zH-bigR/2
units bohr
""")

# Set the computation options
    psi4.set_options({'basis': 'aug-cc-pVDZ'})
    scf_en,scf_wfn = psi4.energy("HF",return_wfn = True)
    psi4.molden(scf_wfn,name_test)
#    Compute the energy
    int_energy_MP2.append(psi4.energy('MP2', bsse_type='CP'))

#print(f'Energy of water molecule: {int_energy} Eh')
