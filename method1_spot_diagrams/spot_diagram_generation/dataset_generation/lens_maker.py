from DiffOptics import diffoptics as do
from raytracing import zemax, ImagingPath, Space, Lens, DielectricInterface
import raytracing.materials as mats
import os
from refractivesqlite import dboperations as DB
from typing import List, Tuple, Dict
from dataclasses import dataclass
import matplotlib.pyplot as plt


import rayopt.zemax
import sys

        
            
GENERAL_MATERIAL_DB_PATH = "refractive.db"
db = DB.Database(GENERAL_MATERIAL_DB_PATH)


def parse_material():
    pass

with open("good_ones.txt", "r") as f:
    good_files = f.read().splitlines()

#print(good_files)
file_ex = "nd/88973"
problematics = []

conv = dict(Space="S", DielectricInterface="I")
values = dict()

for fn in good_files[:]:
    zreader = zemax.ZMXReader(fn)
    surfaces = zreader.surfaces()
    try:
        #with open(fn, "r") as f:
        #    sy = rayopt.zemax.zmx_to_system(f.read())
        #print(sy)
        mg = zreader.matrixGroup()
        #mg.display()
        #plt.show()
        #print(mg.effectiveFocalLengths())
        #print(zreader.matrixGroup())
        surfaces = zreader.lensSurfaces()
        #print(surfaces)
        path = ImagingPath()
        #path.objectHeight = 50
        path.append(Space(d=500))
        #print(mg.elements)
        id = ""
        for s in mg.elements:
            #print(s)
            path.append(s)
            id = id + conv[s.__class__.__name__]
            if id in values.keys():
                values[id] += 1
            else:
                values[id] = 1
        #print(id)
        path.append(Space(d=36.766))
        #print(path)
        #path.display()
        #plt.show()
        #breakpoint()
    except Exception as e:
        print(e)
        problematics.append(f)

print(values)
path = ImagingPath()
path.append(Space(d=500))
path.append(DielectricInterface(n1=1.0, n2=1.5, R=20.0))
path.append(Space(d=4.9))
path.append(DielectricInterface(n1=1.5, n2=1.0, R=float("Inf")))
path.append(Space(d=100))
path.display()
# path.transferMatrix().display()

print(len(problematics))

# find:
# EPD, HFOV half-field-of-view, higher vig., lower vig., z
# f-number: EFL/EPD