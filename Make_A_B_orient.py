#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Aug 20 00:40:11 2023

@author: piotrzuchowski
"""
#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 29 11:13:50 2018

purpose: for given xyz file make its clones with different separations of monomers 
along the vector that connects centers of masses

- first split xyz file into two subsystems
- read in molecule using molmod module
- calculate centers of masses  of A and  B
- define new coordinates of  rA' = rA
   

@author: piotrzuchowski
"""

from molmod import *
import os
import numpy as np
import re
from matplotlib import pyplot as plt
import matplotlib.pyplot as plt
from molmod.io.xyz import *
from matplotlib.animation import PillowWriter, FuncAnimation
import sys

file_name="test"  #sys.argv[1]
print(file_name)

# Function to update the plot
def update(num, molecules, ax):
    ax.clear()
    molecule = molecules[num]
    x, y, z = molecule.coordinates.transpose()
    ax.scatter(x, y, z, c='b', marker='o')
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    ax.set_zlim(-10, 10)
    plt.savefig(f"images/frame_{num}.png")


def compute_inertia_tensor(coordinates, masses):
    """Compute the inertia tensor for given atomic coordinates and masses."""
    center_of_mass = np.sum(coordinates * masses[:, np.newaxis], axis=0) / np.sum(masses)
    translated_coords = coordinates - center_of_mass
    inertia_tensor = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            if i == j:
                inertia_tensor[i, j] = np.sum(masses * (np.sum(translated_coords**2, axis=1) - translated_coords[:, i]**2))
            else:
                inertia_tensor[i, j] = -np.sum(masses * translated_coords[:, i] * translated_coords[:, j])
    
    return inertia_tensor

def rotmat(ad, bd, gd):
    """
    Construct the rotation matrix corresponding to the ZYZ Euler angles ad, bd, gd (in radians).
    """
    sad = np.sin(ad)
    sbd = np.sin(bd)
    sgd = np.sin(gd)
    cad = np.cos(ad)
    cbd = np.cos(bd)
    cgd = np.cos(gd)
    
    u = np.zeros((3, 3))
    u[0, 0] = cad * cbd * cgd - sad * sgd
    u[0, 1] = -cad * cbd * sgd - sad * cgd
    u[0, 2] = cad * sbd
    u[1, 0] = sad * cbd * cgd + cad * sgd
    u[1, 1] = -sad * cbd * sgd + cad * cgd
    u[1, 2] = sad * sbd
    u[2, 0] = -sbd * cgd
    u[2, 1] = sbd * sgd
    u[2, 2] = cbd
    
    return u
def rotmatXYZ(ad, bd, gd):
    """
    Construct the rotation matrix corresponding to the XYZ Euler angles ad, bd, gd (in radians).
    """
    sad = np.sin(ad)
    sbd = np.sin(bd)
    sgd = np.sin(gd)
    cad = np.cos(ad)
    cbd = np.cos(bd)
    cgd = np.cos(gd)
    
    u = np.zeros((3, 3))
    u[0, 0] = cbd * cgd
    u[0, 1] = -cbd * sgd
    u[0, 2] = sbd
    u[1, 0] = cad * sgd + cgd * sad * sbd
    u[1, 1] = cad * cgd - sad * sbd * sgd
    u[1, 2] = -cbd * sad
    u[2, 0] = sad * sgd - cad * cgd * sbd
    u[2, 1] = cgd * sad + cad * sbd * sgd
    u[2, 2] = cad * cbd
    
    return u

def reorient_on_inertia_axes(coordinates, masses):
    """Reorient molecule along its principal axes of inertia."""
    # Compute inertia tensor
    inertia_tensor = compute_inertia_tensor(coordinates, masses)

    # Compute eigenvectors (principal axes)
    eigenvalues, eigenvectors = np.linalg.eigh(inertia_tensor)
    # Sort eigenvectors based on the magnitude of eigenvalues in ascending order
    sorted_indices = np.argsort(eigenvalues)
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    # Rotate the molecule's coordinates using the matrix of eigenvectors
    reoriented_coordinates = coordinates.dot(sorted_eigenvectors)
    return reoriented_coordinates




def plot_molecule_from_object(molecule):
    """
    Plots a molecule with point sizes proportional to atomic masses using data from a Molmod Molecule object.

    Parameters:
    - molecule (Molecule): The Molmod Molecule object.
    """
    
    # Extract atomic numbers and coordinates from the Molecule object
    atomic_numbers = molecule.numbers
    coordinates = molecule.coordinates
    normalized_numbers = atomic_numbers / np.max(atomic_numbers) * 100  # Scaling factor of 100 is arbitrary; adjust as needed
    
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    
    
    for i, coord in enumerate(coordinates):
        ax.scatter(*coord, s=normalized_numbers[i])  # Size of the point is proportional to normalized mass

    ax.set_xlabel('X axis (au)')
    ax.set_ylabel('Y axis (au)')
    ax.set_zlabel('Z axis (au)')
    ax.set_xlim((-2,2))
    ax.set_ylim((-2,2))
    plt.show()

# Example usage
# Let's assume you've already defined a Molecule object called "my_molecule".
# Just call the function with this object:

# from molmod.molecules import Molecule
# my_molecule = Molecule(...)  # your original molecule definition
# plot_molecule_from_object(my_molecule)


#
#      
#
#

name_xyz_file = file_name+".xyz"
molecule_dimer_data = open(name_xyz_file, "r")

molecule_dimer_data = XYZFile(name_xyz_file)
d = molecule_dimer_data.titles
mol = molecule_dimer_data.get_molecule(0)
mol.set_default_masses()
mol.set_default_graph()

# 
# here I read the information from second line of XYZ file which is an information how to split 
# XYZ file into two monomers
#


tt=re.findall("na=\s*(\S+)\s+nb=\s*(\S+)\s+sa=\s*(\S+)\s+sb=\s*(\S+)\s+A=\s*(\S+)",d[0])


na=int(tt[0][0])   # number of atoms of A
nb=int(tt[0][1])   # number of atoms of B
spin_a=int(tt[0][2]) 
spin_b=int(tt[0][3])
AA=int(tt[0][4])  #  where monomer B  starts (based on that numer of atoms of A is calculated)
AB=mol.size  # how many atoms is in dimer 
BB=AB-AA

mol_a=molecule_dimer_data.geometries[0,:AA] 
mol_b=molecule_dimer_data.geometries[0,AA:AB+1]

mol_a_numbers = molecule_dimer_data.numbers[:AA]
mol_b_numbers = molecule_dimer_data.numbers[AA:AB+1]

mol_a_m=mol.masses[:AA]
mol_b_m=mol.masses[AA:AB+1]


RcmA=(mol_a*mol_a_m.reshape((-1,1))).sum(axis=0)/sum(mol.masses[:AA])
RcmB=(mol_b*mol_b_m.reshape((-1,1))).sum(axis=0)/sum(mol.masses[AA:AB+1])

Rcmhalf=0.5*(RcmA+RcmB)
Re=np.linalg.norm(RcmA-RcmB)

series_Re=[0.8,0.9,1.0,1.2,1.5,2.0]
series_Re=[2.0]


a_new_coord=mol_a-Rcmhalf
b_new_coord=mol_b-Rcmhalf

a_new_com=RcmA-Rcmhalf
b_new_com=RcmB-Rcmhalf

a_new_com_norm=np.linalg.norm(a_new_com)
b_new_com_norm=np.linalg.norm(b_new_com)

mbsym=('H',)
molecule_dimer_datamb=molecule_dimer_data
molecule_dimer_datamb.symbols=molecule_dimer_data.symbols+mbsym
molecule_dimer_datamb.titles[0]=molecule_dimer_datamb.titles[0]+' MB'

list_alpha = []
list_beta  = []
list_gamma = []


for ii in series_Re:
    for i_alpha in list_alpha:
        for i_beta in list_beta:
            for i_gamma in list_gamma:
                newRe=Re*ii
                alpha_a = 0*np.pi/180.0 
                beta_a ==0*np.pi/180.0
                gamma_a = 120*np.pi/180.0
                rotmat_a = rotmat(alpha_a, beta_a, gamma_a)

                mol_a_only = Molecule(mol_a_numbers,mol_a)
                mol_b_only = Molecule(mol_b_numbers,mol_b)

                mol_a_reoriented_coord = reorient_on_inertia_axes(mol_a, mol_a_m)
                mol_b_reoriented_coord = reorient_on_inertia_axes(mol_b, mol_b_m)
                mol_b_reoriented = Molecule(mol_b_numbers,mol_b_reoriented_coord)
                dA=transformations.Translation(-a_new_com)
                dB=transformations.Translation((b_new_com/b_new_com_norm)*newRe-b_new_com)
                dB=transformations.Translation(-b_new_com)
                RotA = transformations.Rotation(rotmat_a)
#    RotA =  = transformations.Rotation(rotmat_a)
                mol_a_rotated_coord = RotA.apply_to(mol_a_reoriented_coord)   
                RshiftedA=dA.apply_to(a_new_coord)
                RshiftedB=dB.apply_to(b_new_coord)
                mol_a=mol_a_rotated_coord
                mol_b=RshiftedB



                mol_ab = np.concatenate((mol_a,mol_b),axis=0)
                mol.coordinates = mol_ab
                mol.write_to_file(file_name+"_"+str(ii)+".xyz")
                mol_a_reoriented = Molecule(mol_a_numbers,mol_a_rotated_coord)
                mol_b_reoriented.write_to_file(file_name+"_b.xyz")
                mol_a_reoriented.write_to_file(file_name+"_a.xyz")
    

                # print(compute_inertia_tensor(mol_b, mol_b_m))
                # print(compute_inertia_tensor(mol_b_reoriented_coord, mol_b_m))

#    molecule_dimer_datamb.numbers=np.concatenate((molecule_dimer_datamb.numbers,np.array([100])),axis=0)
#    mbcoords=np.concatenate((mol_ab,np.array([[0,0,0]])),axis=0)
#    mbcoords2=mbcoords.reshape(1,AB+1,3)
#    molecule_dimer_datamb.geometries=mbcoords2
#    molecule_dimer_datamb.write_to_file(file_name+"_mb_"+str(ii)+".xyz",file_unit=angstrom)
 


