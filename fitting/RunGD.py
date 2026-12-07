import sys
import os
from math import log
from NNetCalc import nParameters
from NNetCalc import runsim as objfunc
from NNetCalc import tf_minimize as minima

filename = "Parameters.dat"

par = []
with open(filename, 'r') as parfile:
    for line in parfile:
        newpar = float(line.split()[0])
        par.append(newpar)
score, Parameters = minima(par,learn_rate=1.0e-4 ,nepoch = 200000, usemask=True)
print(Parameters)
with open("GD_outset.dat","w") as outfile:
    for i in range(len(Parameters)):
        outfile.write(str(Parameters[i])+"\n")
