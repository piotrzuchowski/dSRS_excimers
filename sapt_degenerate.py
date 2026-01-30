#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan 13 14:49:34 2024

@author: piotrzuchowski
"""

import numpy
import psi4

def load_xyz():
    with open('input.txt', 'r') as file:
        lines = file.readlines()

    # The first line in an XYZ file is the number of atoms
    num_atoms = int(lines[0])

    # The second line in an XYZ file is a comment or blank
    comment = lines[1]

    # The rest of the lines are the atom coordinates
    atoms = []
    for line in lines[2:]:
        atom, x, y, z = line.split()
        atoms.append((atom, float(x), float(y), float(z)))

    return num_atoms, comment, atoms

num_atoms, comment, atoms = load_xyz()



