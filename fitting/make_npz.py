#!/usr/bin/env python
"""Build the training/test npz files of one metal from data/xyz/<met>.xyz.

The xyz holds, in order: the monomer (config_type=monomer), then every training and
test structure in npz order, labelled split=train|test and config_type=bulk|EOS|surface.
Surface frames are the DFT slabs, rotated so that a is along x and b lies in the xy plane; for the fit
each slab is repeated in-plane to at least 2 * R_CUT_MAX (replicate). Energy stays per atom of the slab.

    target   = energy / N - E_monomer            (eV/atom, float32)
    features = N x N distance matrix (matscipy neighbour_list, cutoff = L/2 - 0.05,
               L = min(cell diagonal, 2 * R_CUT_MAX)), padded to the largest structure
               of each category

Usage:
    python make_npz.py Ag [--data ../data/xyz] [--out .]
"""
import argparse
import math
import os
import tempfile

import numpy as np
from ase.io import read
from matscipy.neighbours import neighbour_list

# largest cutoff (A) per metal
R_CUT_MAX = {
    "Ag": 8.208712722296, "Al": 8.07848595732747, "Au": 8.3425770629495,
    "Cu": 7.15486134, "Ir": 7.707858670334, "Ni": 6.950291731896,
    "Pb": 9.97901898, "Pd": 7.834603149969, "Pt": 7.88630072377,
    "Rh": 7.611944346085,
}
DATA_ORDER = ["bulk", "EOS", "surface"]


def replicate(slab, rcut):
    """Slab repeated in-plane to at least 2 * rcut (written and read as POSCAR, as in the original fit)."""
    m = math.ceil(rcut * 2 / slab.cell[0][0])
    n = math.ceil(rcut * 2 / slab.cell[1][1])
    with tempfile.TemporaryDirectory() as tmp:
        poscar = os.path.join(tmp, "rep.poscar")
        slab.repeat((m, n, 1)).write(poscar, format="vasp")
        return read(poscar)


def dist_matrix(atoms, maxatoms, rcut_max):
    cell = atoms.cell
    cell_size = min(cell[0][0], cell[1][1], cell[2][2], rcut_max * 2)
    out = np.zeros((maxatoms, maxatoms), dtype=np.float32)
    i, j, d = neighbour_list("ijd", atoms, cutoff=cell_size / 2.0 - 0.05)
    out[i, j] = d
    return out


def build(met, data_dir, out_dir):
    frames = read(os.path.join(data_dir, f"{met}.xyz"), index=":")
    monomer = [a for a in frames if a.info["config_type"] == "monomer"]
    assert len(monomer) == 1 and len(monomer[0]) == 1
    e_monomer = monomer[0].get_potential_energy()
    frames = [a for a in frames if a.info["config_type"] != "monomer"]
    rcut = R_CUT_MAX[met]

    geom = [replicate(a, rcut) if a.info["config_type"] == "surface" else a for a in frames]
    maxsize = {c: max(len(g) for a, g in zip(frames, geom) if a.info["config_type"] == c) for c in DATA_ORDER}

    os.makedirs(out_dir, exist_ok=True)
    p = lambda name: os.path.join(out_dir, name)
    for split, S in (("test", "Test"), ("train", "Train")):
        data, energies, sizes = {}, {}, {}
        for c in DATA_ORDER:
            sel = [(a, g) for a, g in zip(frames, geom) if a.info["split"] == split and a.info["config_type"] == c]
            mats = []
            for a, g in sel:
                dl = dist_matrix(g, maxsize[c], rcut)
                assert not np.any((dl > 0.1) & (dl < 1.5)), f"{met}: distance below 1.5 A"
                mats.append(dl)
            data[c] = np.concatenate(mats, axis=0) if mats else None
            energies[c] = np.array([a.get_potential_energy() / len(a) - e_monomer for a, g in sel], dtype=np.float32)
            sizes[c] = np.array([len(g) for a, g in sel], dtype=np.int32)
        np.savez(p(f"{met}_{S}Data"), **data)
        np.savez(p(f"{met}_{S}Energies"), **energies)
        np.savez(p(f"{met}_{S}Sizes"), **sizes)
    print(f"{met}: npz written to {out_dir}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metal")
    ap.add_argument("--data", default=os.path.join(here, "..", "data", "xyz"), help="folder with <met>.xyz")
    ap.add_argument("--out", default=".", help="output folder")
    a = ap.parse_args()
    build(a.metal, a.data, a.out)
