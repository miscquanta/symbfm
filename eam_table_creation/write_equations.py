#!/usr/bin/env python
"""Write the pair, density and embedding equations of a parameter set to equations.txt.

The parameters (one per line, e.g. ../fitting/Parameters.dat or the GD output
../fitting/GD_outset.dat) are put into the symbolic network with the activation functions,
cutoffs and deadzone mask of ../fitting/NNetCalc.py, exactly as runsim() does, and the
network is printed as equations.

Usage:
    python write_equations.py                                   # ../fitting/Parameters.dat -> equations.txt
    python write_equations.py ../fitting/GD_outset.dat --out equations.txt
    python write_equations.py --fitting /path/to/other/fitting  # that folder's NNetCalc.py and Parameters.dat
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FITTING = os.path.join(HERE, "..", "fitting")

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("parameters", nargs="?", default=None,
                 help="parameter file (default: Parameters.dat in the fitting folder)")
_ap.add_argument("--fitting", default=FITTING,
                 help="fitting folder whose NNetCalc.py (activation functions, cutoff, metal) is used (default ../fitting)")
_ap.add_argument("--out", default=os.path.join(HERE, "equations.txt"), help="default: equations.txt in this folder")
_args = _ap.parse_args() if __name__ == "__main__" else None
if _args:
    FITTING = os.path.abspath(_args.fitting)
    _args.parameters = os.path.abspath(_args.parameters or os.path.join(FITTING, "Parameters.dat"))
    _args.out = os.path.abspath(_args.out)

# use the network, activation functions and cutoffs of the fitting code
# (NNetCalc reads/builds its npz relative to the fitting folder, so import it from there)
sys.path.insert(0, os.path.abspath(FITTING))
_cwd = os.getcwd()
os.chdir(FITTING)
import NNetCalc as nc  # noqa: E402
os.chdir(_cwd)


def get_equations(parameters, usemask=True, upcutoffval=10.0):
    """Return (pair, density, embed) equation strings for a parameter list (same steps as NNetCalc.runsim)."""
    upd_upcutoffval = upcutoffval + nc.zonewidth / 2
    parameters = [x if abs(x) <= upd_upcutoffval else 0 for x in parameters]
    model = nc.ForcefieldModel(rcut=nc.RCUT, symbasis=nc.activation_funcs, maxatoms=2)
    if usemask:
        weights = [nc.deadzone(x, nc.xlow, nc.xhigh)[0] for x in parameters]
    else:
        weights = list(parameters)
    curweight = model.get_npweights()
    cnt = -1
    for i, row in enumerate(curweight):
        for j, _ in np.ndenumerate(row):
            cnt += 1
            curweight[i][j] = weights[cnt]
    model.set_npweights(curweight)
    pair, density, embed = model.pretty_output()
    return str(pair), str(density), str(embed)


def write_equations(parameters, path, rcut=nc.R_CUT_MAX, element=nc.met):
    pair, density, embed = get_equations(parameters)
    with open(path, "w") as f:
        f.write(f"element = {element}\n")
        f.write(f"rcut = {rcut!r}\n")
        f.write(f"pair = {pair}\n")
        f.write(f"density = {density}\n")
        f.write(f"embed = {embed}\n")
    return path


if __name__ == "__main__":
    a = _args
    par = [float(line.split()[0]) for line in open(a.parameters) if line.strip()]
    path = write_equations(par, a.out)
    print("\n" + open(path).read(), end="")
    print("written:", path)
