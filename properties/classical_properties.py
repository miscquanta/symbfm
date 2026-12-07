"""EAM/FS (classical potential) properties of a single-element metal: one function per property.

Every function takes ONE structure file, the element and the EAM/FS table, runs in `workdir`
(LAMMPS writes its files there) and returns the result. Structure files: VASP (POSCAR/CONTCAR)
for elastic_constants, surface_energies, phase_energy and phonon_band; VASP or LAMMPS data
(.lmp/.data) for the others. Input templates for elastic constants and phonons are read from
./property_templates next to this file.

    energy_forces(xyz_file, met, pot_file)               -> (DataFrame energies, DataFrame forces)
    cohesive_energy(structure, met, pot_file)            -> (E_coh (eV/atom), a (Angstrom))
    vacancy_energy(structure, met, pot_file)             -> vacancy formation energy (eV)
    elastic_constants(structure, met, pot_file)          -> (C11, C12, C66) (GPa)
    eos_curves(structure, met, pot_file)                 -> DataFrame: tensile/bulk/shear (meV/atom) vs strain (%)
    surface_energies(structure, met, pot_file)           -> DataFrame: unmin/min/box (J/m^2) for 13 surfaces
    bain_path(structure, met, pot_file)                  -> {c/a: energy (eV/atom)}
    phase_energy(structure, met, pot_file, box_relax)    -> energy (eV/atom) after relaxation
    grain_boundary_energy(gb_structure, bulk_structure, met, pot_file) -> GB energy (J/m^2)
    adatom_scan(met, pot_file, rcut)                     -> {height (A): adatom energy (eV)}
    phonon_band(structure, met, pot_file)                -> path of phonopy band.yaml

Example:
    from classical_properties import cohesive_energy
    e_coh, a = cohesive_energy(structure_file, "Ag", "Ag.eam.fs")
"""
import contextlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd
from periodictable import elements
from lammps import lammps
from ase import Atoms
from ase.build import bulk, fcc111, add_adsorbate, surface
from ase.calculators.lammpslib import LAMMPSlib
from ase.io import read, write
from ase.optimize import BFGS
try:
    from ase.filters import ExpCellFilter, UnitCellFilter
except ImportError:
    from ase.constraints import ExpCellFilter, UnitCellFilter


# ==============================================================================
# 1. Settings and LAMMPS helpers
# ==============================================================================
ROOT = Path(__file__).resolve().parent
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")   # lmp, phonopy of this Python
TEMPLATES = ROOT / "property_templates"   # LAMMPS/phonopy input templates: elastic, phonon
SURFACE_INDICES = [100, 110, 111, 210, 211, 221, 310, 311, 320, 321, 322, 331, 332]
SURFACE_LAYERS = 15                       # atomic layers of the slabs used for the published surface energies
lmp = None                                # one LAMMPS instance, created at the first calculation


def get_atomic_mass(met):
    return elements.symbol(met).mass


def eam_lammps_state(geofile=None, mass=1.0, met="", pot_file="", struct=None, outdatafile=None, BoxDim=None,
                     relax=False, box=False, per=True, vmax=0.001, gb_minim=False):
    """Load a structure into LAMMPS with the EAM/FS table and (optionally) relax it."""
    global lmp
    if lmp is None:
        lmp = lammps()
    for c in ["clear", "log log.equil", "dimension 3", "box tilt large", "units metal", "atom_style atomic",
              "atom_modify map array", "boundary p p p "]:
        lmp.command(c)
    if not per:
        lmp.command("boundary p p f")

    if geofile is not None:
        lmp.command(f"read_data {geofile}")
    else:
        lmp.command(f"region mybox block 0 {BoxDim} 0 {BoxDim} 0 {BoxDim}")
        lmp.command("create_box 1 mybox")
        lmp.command(f"mass 1 {mass}")
        for x, y, z in struct:
            lmp.command(f"create_atoms 1 single {x} {y} {z}")

    for c in ["pair_style eam/fs", "neighbor 2.0 bin", "neigh_modify every 1 delay 0 check yes",
              f"pair_coeff * * {pot_file} {met}"]:
        lmp.command(c)

    if relax and box and gb_minim:
        # grain-boundary recipe used for the published GB energies
        for c in ["fix 1 all box/relax iso 0.0 vmax 0.0001", "min_style cg", "minimize 1.0e-12 1.0e-12 10000 10000", "unfix 1",
                  "min_style fire", "min_modify dmax 0.01", "minimize 1.0e-12 1.0e-12 10000 10000",
                  "velocity all set 0.0 0.0 0.0",
                  "fix 1 all box/relax aniso 0.0 vmax 0.0001", "min_style cg", "minimize 1.0e-12 1.0e-12 10000 10000", "unfix 1"]:
            lmp.command(c)
    elif relax:
        if box:
            lmp.command(f"fix 1 all box/relax aniso 0.0 vmax {vmax}")
        lmp.command("min_style cg")
        lmp.command("minimize 1.0e-12 1.0e-12 10000 10000")
        if box:
            lmp.command("unfix 1")

    if outdatafile is not None:
        lmp.command(f"write_data {outdatafile}")
    return lmp


def get_pe_natoms(lmp):
    """(potential energy per atom (eV), number of atoms) of the current LAMMPS state."""
    lmp.command("variable potential equal pe/atoms")
    lmp.command("variable natoms equal atoms")
    lmp.command("run 0 pre no")
    return lmp.extract_variable("potential", None, 0), int(lmp.extract_variable("natoms", None, 0))


def get_lattices(lmp):
    """Box lengths a, b, c (A) and angles (deg) of the current LAMMPS state."""
    lmp.command("variable alat equal lx")
    lmp.command("variable blat equal ly")
    lmp.command("variable clat equal lz")
    box = lmp.extract_box()
    a1, b1, c1 = box[2], box[3], box[4]
    alat = lmp.extract_variable("alat", None, 0)
    blat = lmp.extract_variable("blat", None, 0)
    clat = lmp.extract_variable("clat", None, 0)
    return {"a": alat, "b": blat, "c": clat,
            "alpha": np.degrees(np.arccos(c1 / blat)),
            "beta": np.degrees(np.arccos(b1 / alat)),
            "gamma": np.degrees(np.arccos(a1 / alat))}


def get_lammps_dat_from_vasp(structure="", outfile=""):
    write(outfile, read(structure), format="lammps-data", atom_style="atomic", force_skew=True)


def _fill_template(src, dst, params):
    """Copy a property template, replacing the $des_* placeholders."""
    with open(src) as f:
        text = Template(f.read()).substitute(params)
    with open(dst, "w") as f:
        f.write(text)
    return text


@contextlib.contextmanager
def _in_dir(workdir):
    """Run inside workdir (created if needed); LAMMPS and phonopy write their files there."""
    workdir = os.path.abspath(workdir)
    os.makedirs(workdir, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        yield workdir
    finally:
        os.chdir(cwd)


def _as_lammps_data(structure, workdir):
    """LAMMPS data file of the structure (LAMMPS data files are used as they are)."""
    structure = os.path.abspath(structure)
    if structure.endswith((".lmp", ".data")) or os.path.basename(structure) == "lmp_file":
        return structure
    out = os.path.join(workdir, os.path.basename(structure) + ".lmp")
    write(out, read(structure), format="lammps-data", masses=True, force_skew=True, atom_style="atomic")
    return out


# ==============================================================================
# 2. Energies and forces on the DFT dataset (data/xyz)
# ==============================================================================
def energy_forces(xyz_file, met, pot_file, workdir="."):
    """Energies and forces of every DFT frame in xyz_file (data/xyz/<met>.xyz) with the potential;
    writes <met>_energies.csv and <met>_forces.csv and returns them as DataFrames.

    ref_energy  = DFT energy (TOTEN) / N  -  monomer DFT energy   (eV/atom)
    pred_energy = potential energy / N                            (eV/atom)
    Forces are compared in the frame of the xyz file (eV/Angstrom).
    """
    xyz_file, pot_file = os.path.abspath(xyz_file), os.path.abspath(pot_file)
    with _in_dir(workdir) as wd:
        frames = read(xyz_file, index=":")
        mon = [a for a in frames if a.info["config_type"] == "monomer"][0].get_potential_energy()
        frames = [a for a in frames if a.info["config_type"] != "monomer"]
        calc = LAMMPSlib(lmpcmds=["pair_style eam/fs", f"pair_coeff * * {pot_file} {met}"],
                         atom_types={met: 1}, log_file="lammps.log")
        rows, fl = [], []
        for k, at in enumerate(frames):
            n, info, label = len(at), at.info, f"{k}"
            ref_e = at.get_potential_energy() / n - mon
            ref_f = at.get_forces().copy()
            at.calc = calc
            pred_e = at.get_potential_energy() / n
            pred_f = at.get_forces()
            rows.append(dict(metal=met, structure=label, category=info["config_type"], split=info["split"],
                             eos_type=info.get("eos_type", ""), strain=info.get("strain", ""),
                             miller_index=info.get("miller_index", ""),
                             natoms=n, ref_energy=ref_e, pred_energy=pred_e,
                             force_mae=float(np.abs(pred_f - ref_f).mean())))
            for i in range(n):
                fl.append((label, i, *ref_f[i], *pred_f[i]))
        energies = pd.DataFrame(rows)
        forces = pd.DataFrame(fl, columns=["structure", "atom", "ref_fx", "ref_fy", "ref_fz",
                                           "pred_fx", "pred_fy", "pred_fz"])
        energies.to_csv(f"{wd}/{met}_energies.csv", index=False)
        forces.to_csv(f"{wd}/{met}_forces.csv", index=False)
        return pd.read_csv(f"{met}_energies.csv"), pd.read_csv(f"{met}_forces.csv")


# ==============================================================================
# 3. Cohesive energy, lattice constant and vacancy (fcc cell, e.g. 4x4x4 = 256 atoms)
# ==============================================================================
def cohesive_energy(structure, met, pot_file, ncell=4, workdir="."):
    """Box-relaxed fcc cell -> (cohesive energy (eV/atom), lattice constant (A) = box length / ncell)."""
    with _in_dir(workdir) as wd:
        lmp = eam_lammps_state(geofile=_as_lammps_data(structure, wd), mass=get_atomic_mass(met), met=met,
                               pot_file=os.path.abspath(pot_file), relax=True, box=True)
        ce, _ = get_pe_natoms(lmp)
        return ce, get_lattices(lmp)["a"] / ncell


def vacancy_energy(structure, met, pot_file, workdir="."):
    """Vacancy formation energy (eV): box-relaxed fcc cell, atom 55 removed, cell and positions relaxed again.
    E_vac = (e_vac - e_bulk) * (N - 1) with e = energy per atom; writes vacancy/<met>_vac_file_rank0.lmp."""
    with _in_dir(workdir) as wd:
        lmp = eam_lammps_state(geofile=_as_lammps_data(structure, wd), mass=get_atomic_mass(met), met=met,
                               pot_file=os.path.abspath(pot_file), relax=True, box=True)
        e_bulk, _ = get_pe_natoms(lmp)
        os.makedirs(os.path.join(wd, "vacancy"), exist_ok=True)
        for c in ["group dl_group id 55", "delete_atoms group dl_group",
                  "fix 1 all box/relax aniso 0.0 vmax 0.001", "min_style cg",
                  "minimize 1.0e-12 1.0e-12 10000 10000", "unfix 1",
                  f"write_data {wd}/vacancy/{met}_vac_file_rank0.lmp"]:
            lmp.command(c)
        e_vac = lmp.extract_variable("potential", None, 0)
        natoms = int(lmp.extract_variable("natoms", None, 0))
        return (e_vac - e_bulk) * natoms


# ==============================================================================
# 4. Elastic constants (LAMMPS in.elastic, fcc unit cell)
# ==============================================================================
def elastic_constants(structure, met, pot_file, workdir="."):
    """C11, C12, C66 (GPa) with LAMMPS in.elastic (templates in property_templates/elastic)."""
    with _in_dir(workdir) as wd:
        tdir = TEMPLATES / "elastic"
        for f in os.listdir(tdir):
            if os.path.isfile(tdir / f):
                shutil.copy(tdir / f, os.path.join(wd, f))
        _fill_template(tdir / "init.mod", f"{wd}/init.mod",
                       {"des_mass": str(get_atomic_mass(met)), "des_met": met, "des_file": f"{wd}/elastic.data"})
        _fill_template(tdir / "potential.mod", f"{wd}/potential.mod",
                       {"des_pot_file": os.path.abspath(pot_file), "des_met": met, "des_pot_type": "eam/fs"})
        get_lammps_dat_from_vasp(structure=os.path.abspath(structure), outfile=f"{wd}/elastic.data")
        subprocess.run("lmp -in in.elastic", shell=True, cwd=wd, check=True)
        c = {}
        with open(f"{wd}/log.lammps") as f:
            for line in f:
                for name in ("C11", "C12", "C66"):
                    if line.startswith(f"Elastic Constant {name}"):
                        c[name] = round(float(line.split()[-2]), 2)
        return c["C11"], c["C12"], c["C66"]


# ==============================================================================
# 5. Energy-strain curves (tensile, bulk, shear; +-5 % in 0.5 % steps)
# ==============================================================================
def _apply_strain(lmp, strain, str_type):
    """Deform the LAMMPS box by `strain` steps of 0.1 % (erate 1/ps, timestep 1 fs)."""
    sign = "-1.0" if strain < 0 else "1.0"
    axes = {"bulk": f"x erate {sign} y erate {sign} z erate {sign}",
            "tensile": f"x erate {sign}",
            "shear": f"xy erate {sign}"}[str_type]
    lmp.command(f"fix        4 all deform 1 {axes} units box remap x")
    lmp.command("timestep 0.001")
    lmp.command(f"run {abs(strain)}")
    lmp.command("unfix 4")
    return lmp


def eos_curves(structure, met, pot_file, workdir="."):
    """Tensile / bulk / shear energy curves (meV/atom, index = strain in %) of the box-relaxed cell."""
    pot_file = os.path.abspath(pot_file)
    with _in_dir(workdir) as wd:
        unit_cell = _as_lammps_data(structure, wd)
        curves = {}
        for name in ("tensile", "bulk", "shear"):
            vals = {}
            lmp = eam_lammps_state(geofile=unit_cell, met=met, pot_file=pot_file, relax=True, box=True)
            vals[0.0] = round(get_pe_natoms(lmp)[0] * 1000, 1)
            for key in np.arange(0.5, 5.1, 0.5):          # positive strains, 0.5 % per step
                vals[key] = round(get_pe_natoms(_apply_strain(lmp, 5, name))[0] * 1000, 3)
            lmp = eam_lammps_state(geofile=unit_cell, met=met, pot_file=pot_file, relax=True, box=True)
            for key in np.arange(-0.5, -5.1, -0.5):       # negative strains
                vals[key] = round(get_pe_natoms(_apply_strain(lmp, -5, name))[0] * 1000, 3)
            curves[name] = vals
        return pd.DataFrame(curves).sort_index()


# ==============================================================================
# 6. Surface energies (fcc unit cell, 15-layer slabs, 20 A vacuum)
# ==============================================================================
def surface_energies(structure, met, pot_file, layers=SURFACE_LAYERS, indices=SURFACE_INDICES, workdir="."):
    """Surface energies (J/m^2) of the fcc unit cell `structure`: unrelaxed, relaxed and box-relaxed slabs.
    layers=None picks the number of layers for a ~16 A thick slab."""
    pot_file, mass = os.path.abspath(pot_file), get_atomic_mass(met)
    with _in_dir(workdir) as wd:
        read(os.path.abspath(structure)).write(f"{wd}/bulk.lmp", format="lammps-data", force_skew=True)
        fcc_path = f"{wd}/min_unitcell.lmp"
        lmp = eam_lammps_state(geofile=f"{wd}/bulk.lmp", mass=mass, met=met, pot_file=pot_file,
                               relax=True, box=True, outdatafile=fcc_path)
        e_bulk = get_pe_natoms(lmp)[0]
        res = {"unmin": {}, "min": {}, "box": {}}
        for row in indices:
            hkl = tuple(int(x) for x in str(row))
            fcc = read(fcc_path, format="lammps-data")
            nlay = layers
            if nlay is None:
                slab8 = surface(lattice=fcc, indices=hkl, layers=8, vacuum=0)
                nlay = 16 // (slab8.cell[2][2] / 8) + 1
            slab = surface(lattice=fcc, indices=hkl, layers=int(nlay), vacuum=20)
            slab_file = f"{wd}/{row}_unminimized"
            slab.write(slab_file, format="lammps-data", force_skew=True)
            area, n = slab.cell.areas()[2], slab.get_global_number_of_atoms()
            for key, kw in (("unmin", {}),
                            ("min", {"relax": True, "outdatafile": f"{wd}/{row}_minimized"}),
                            ("box", {"relax": True, "box": True, "outdatafile": f"{wd}/{row}_box_minimized"})):
                l = eam_lammps_state(geofile=slab_file, mass=mass, met=met, pot_file=pot_file, **kw)
                res[key][row] = n * 16.02176565 * (get_pe_natoms(l)[0] - e_bulk) / (2 * area)
        return pd.DataFrame(res)


# ==============================================================================
# 7. Bain path and phase energies
# ==============================================================================
def bain_path(structure, met, pot_file, ca_list=None, workdir="."):
    """Tetragonal Bain path {c/a: energy (eV/atom)} at the volume of the box-relaxed fcc cell (3x3x3 repeat)."""
    if ca_list is None:
        ca_list = [round(x, 3) for x in np.arange(0.6, 1.1505, 0.001)]
    pot_file = os.path.abspath(pot_file)
    with _in_dir(workdir) as wd:
        eam_lammps_state(geofile=_as_lammps_data(structure, wd), met=met, pot_file=pot_file,
                         relax=True, box=True, outdatafile="bulk.lmp")
        atoms = read("bulk.lmp", format="lammps-data").repeat((3, 3, 3))
        atoms.calc = LAMMPSlib(lmpcmds=["pair_style eam/fs", f"pair_coeff * * {pot_file} {met}"], log_file="lammps.log")
        V0, nat = atoms.get_volume(), len(atoms)
        energies = {}
        for ca in ca_list:
            a = (V0 / ca) ** (1.0 / 3.0)
            atoms.set_cell([[a, 0, 0], [0, a, 0], [0, 0, V0 / a ** 2]], scale_atoms=True)
            BFGS(atoms, logfile=None).run(fmax=1e-6)
            energies[round(ca, 3)] = atoms.get_potential_energy() / nat
        return energies


def phase_energy(structure, met, pot_file, box_relax=True, workdir="."):
    """Energy (eV/atom) of a crystal structure after BFGS relaxation (positions; + cell if box_relax);
    writes <structure>_relaxed.lmp."""
    with _in_dir(workdir):
        atoms = read(os.path.abspath(structure))
        atoms.calc = LAMMPSlib(lmpcmds=["pair_style eam/fs", f"pair_coeff * * {os.path.abspath(pot_file)} {met}"],
                               log_file="lammps.log")
        BFGS(ExpCellFilter(atoms) if box_relax else atoms, logfile=None).run(fmax=1e-6, steps=1000)
        energy = atoms.get_potential_energy() / len(atoms)
        write(f"{os.path.basename(structure)}_relaxed.lmp", atoms, format="lammps-data", force_skew=True, masses=True)
        return energy


# ==============================================================================
# 8. Grain-boundary energy
# ==============================================================================
def grain_boundary_energy(gb_structure, bulk_structure, met, pot_file, workdir="."):
    """GB energy (J/m^2) = (E_gb - E_bulk) * N / (2 * area); bulk cell box-relaxed, GB cell relaxed with the
    published recipe (iso box/relax CG, FIRE, aniso box/relax CG). The area is taken from the relaxed GB cell."""
    pot_file = os.path.abspath(pot_file)
    with _in_dir(workdir) as wd:
        bulk_lmp = eam_lammps_state(geofile=_as_lammps_data(bulk_structure, wd), met=met, pot_file=pot_file,
                                    relax=True, box=True)
        en_bulk, _ = get_pe_natoms(bulk_lmp)
        out = os.path.join(wd, os.path.splitext(os.path.basename(gb_structure))[0] + "_rel.lmp")
        grain_lmp = eam_lammps_state(geofile=_as_lammps_data(gb_structure, wd), met=met, pot_file=pot_file,
                                     relax=True, box=True, outdatafile=out, gb_minim=True)
        en_grain, num_grain = get_pe_natoms(grain_lmp)
        cell = read(out, format="lammps-data", style="atomic").get_cell()
        area = np.linalg.norm(np.cross(cell[0], cell[1]))
        return 16.02177 * (en_grain - en_bulk) * num_grain / (2 * area)


# ==============================================================================
# 9. Adatom scan (adatom above a relaxed (111) slab)
# ==============================================================================
def _check_scan_start(energy_dict):
    """Check the start of the adatom scan for a false minimum or a too short range.
    Returns (True, points to add on the left) or (False, points to drop at the start)."""
    keys = sorted(energy_dict)
    values = [energy_dict[k] for k in keys]
    if values[0] > 0:                                   # scan starts on the repulsive wall
        return True, []
    if keys[0] != keys[values.index(min(values))]:      # negative, but the minimum is further out: probe left
        return True, [round(keys[0] - d, 2) for d in [0.4, 0.3, 0.2, 0.1]]
    hole = [keys[0]]                                    # start is the global minimum (collapse): drop the hole
    for i in range(1, len(values)):
        if values[i] > values[i - 1]:
            hole.append(keys[i])
        else:
            break
    return False, hole


def adatom_scan(met, pot_file, rcut, workdir="."):
    """Adatom energy vs height above a (111) slab built for `met`: coarse scan 0.2*rcut..rcut in 0.1 A,
    then 0.002 A around the minimum. Energy = E(slab+atom) - E(slab) - E(atom).
    Returns {height (A): energy (eV)} and writes <met>_adatom_data.csv."""
    pot_file, rcut = os.path.abspath(pot_file), float(rcut)
    with _in_dir(workdir) as wd:
        calc = LAMMPSlib(lmpcmds=["pair_style eam/fs", f"pair_coeff * * {pot_file} {met}"],
                         atom_types={met: 1}, log_file="lammps.log")
        L = 100.0
        atom = Atoms(symbols=[met], positions=[(L / 2, L / 2, L / 2)], cell=[L, L, L], pbc=(False, False, False))
        atom.calc = calc
        e_monomer = atom.get_potential_energy()

        cell = bulk(met, "fcc", cubic=True)
        cell.calc = calc
        BFGS(UnitCellFilter(cell, scalar_pressure=0.0), logfile=None).run(fmax=0.001)
        slab = fcc111(met, a=cell.cell[0, 0], size=(5, 6, 10), vacuum=10.0, orthogonal=True)
        slab.calc = calc
        BFGS(slab, logfile=None).run(fmax=0.001)
        e_slab = slab.get_potential_energy()

        pos, c = slab.get_positions(), slab.get_cell()
        top = np.where(pos[:, 2] > pos[:, 2].max() - 1.0)[0]
        cx, cy = c[0, 0] / 2.0, c[1, 1] / 2.0
        best_xy, best_d = (0.0, 0.0), float("inf")
        for i in top:                                   # top-layer atom closest to the cell centre
            d = (pos[i, 0] - cx) ** 2 + (pos[i, 1] - cy) ** 2
            if d < best_d:
                best_d, best_xy = d, (pos[i, 0], pos[i, 1])

        def energy(h):
            s = slab.copy()
            s.calc = calc
            add_adsorbate(s, met, height=h, position=best_xy)
            return s.get_potential_energy() - e_slab - e_monomer

        E = {h: energy(h) for h in [round(x, 1) for x in np.arange(round(rcut * 0.2, 1), rcut, 0.1)]}
        E = dict(sorted(E.items()))
        ok, pts = _check_scan_start(E)
        if not ok:
            for k in pts:
                E.pop(k, None)
            pts = []
        h_min = list(E)[int(np.argmin(list(E.values())))]
        for h in [round(x, 3) for x in np.arange(h_min - 0.05, h_min + 0.052, 0.002)] + pts:
            E[h] = energy(h)
        E = dict(sorted(E.items()))
        pd.DataFrame(list(E.items()), columns=["Height", "Energy"]).to_csv(f"{wd}/{met}_adatom_data.csv", index=False)
        return E


# ==============================================================================
# 10. Phonon band structure (LAMMPS + phonopy, 4x4x4 supercell)
# ==============================================================================
PHONON_BAND = "1 1 1    1/2 1/2 1    1/2 1/4 3/4  1/2 1/2 1  3/8 3/8 3/4   0 0 0   1/2 1/2 1/2   5/8 1/4 5/8"
PHONON_BAND_LABELS = r"""$\Gamma$ X W X K $\Gamma$ L U"""


def phonon_band(structure, met, pot_file, band=PHONON_BAND, band_labels=PHONON_BAND_LABELS, band_points=101,
                dim="4 4 4", pa="0 1/2 1/2 1/2 0 1/2 1/2 1/2 0", workdir="."):
    """Phonon band structure with LAMMPS forces and phonopy (templates in property_templates/phonon);
    `structure` is a VASP fcc unit cell. Returns the path of band.yaml (in <workdir>/run)."""
    pot_file, mass = os.path.abspath(pot_file), str(get_atomic_mass(met))
    with _in_dir(workdir) as wd:
        run, tdir = os.path.join(wd, "run"), TEMPLATES / "phonon"
        os.makedirs(run, exist_ok=True)
        _fill_template(tdir / "band.conf", f"{run}/band.conf", {"des_met": met, "des_band_val": band,
                       "des_band_path": band_labels, "des_band_points": str(band_points)})
        script = _fill_template(tdir / "phonon.sh", f"{run}/phonon.sh", {"des_met": met, "des_pa": pa, "des_dim": dim})
        # replace the atomsk call (POSCAR -> POSCAR.lmp) by the equivalent ASE conversion
        script = "\n".join(f'{sys.executable} -c "from ase.io import read, write; '
                           f"write('POSCAR.lmp', read('POSCAR'), format='lammps-data', atom_style='atomic', force_skew=True)\""
                           if "atomsk" in line else line for line in script.splitlines()) + "\n"
        with open(f"{run}/phonon.sh", "w") as f:
            f.write(script)
        for name in ("in.lammps", "in-min.lammps"):
            _fill_template(tdir / name, f"{run}/{name}", {"des_met": met, "des_mass": mass, "des_pot": pot_file})
        shutil.copy(os.path.abspath(structure), f"{run}/POSCAR")
        subprocess.run(["bash", "phonon.sh"], cwd=run, check=True)
        return os.path.join(run, "band.yaml")


# ==============================================================================
# 11. Materials Project structures (phases and grain boundaries)
# ==============================================================================
# Structures from the Materials Project (A. Jain et al., APL Mater. 1, 011002 (2013)); grain boundaries from its
# grain-boundary database (H. Zheng et al., Acta Mater. 186, 40 (2020)). Materials Project data: CC BY 4.0.
API_KEY = ""   # enter your Materials Project API key here (free, https://next-gen.materialsproject.org/api)

# Materials Project ids of the FCC (ground state) and HCP structures used in the paper
PHASE_IDS = {
    "Ag": {"FCC": "mp-124",   "HCP": "mp-10597"},
    "Al": {"FCC": "mp-134",   "HCP": "mp-2647008"},
    "Au": {"FCC": "mp-81",    "HCP": "mp-1008634"},
    "Cu": {"FCC": "mp-30",    "HCP": "mp-989782"},
    "Ir": {"FCC": "mp-101",   "HCP": "mp-2647032"},
    "Ni": {"FCC": "mp-23",    "HCP": "mp-10257"},
    "Pb": {"FCC": "mp-20483", "HCP": "mp-20745"},
    "Pd": {"FCC": "mp-2",     "HCP": "mp-2646997"},
    "Pt": {"FCC": "mp-126",   "HCP": "mp-2647022"},
    "Rh": {"FCC": "mp-74",    "HCP": "mp-2646993"},
}
MP_DIR = ROOT / "mp_structures"


def get_mp_structures(met, out=MP_DIR, phases=True, grain_boundaries=True):
    """Download from the Materials Project (API key: API_KEY above, else MP_API_KEY, else asked on the terminal):
    <out>/phases/<met>/FCC_POSCAR, HCP_POSCAR, phases.csv (id, space group, DFT energy above hull and relative to FCC)
    <out>/grain_boundaries/<met>/<n>_<sigma>_<axis>_<plane>.lmp, grain_data.csv (sigma, type, axis, angle, plane,
    DFT GB energy, work of separation)."""
    import getpass
    from mp_api.client import MPRester
    try:
        key = API_KEY or os.environ.get("MP_API_KEY") or getpass.getpass("Enter Materials Project API key: ")
    except EOFError:
        raise SystemExit("No Materials Project API key: enter it at API_KEY in classical_properties.py or set MP_API_KEY.")
    with MPRester(key) as mpr:
        if phases:
            folder = os.path.join(out, "phases", met)
            os.makedirs(folder, exist_ok=True)
            docs = {str(d.material_id): d for d in mpr.materials.summary.search(
                material_ids=list(PHASE_IDS[met].values()),
                fields=["material_id", "formula_pretty", "structure", "symmetry", "energy_above_hull"])}
            rows = []
            for name, mp_id in PHASE_IDS[met].items():
                doc = docs[mp_id]
                doc.structure.to(filename=os.path.join(folder, f"{name}_POSCAR"), fmt="poscar")
                rows.append({"material_id": mp_id, "formula": doc.formula_pretty, "space_group": doc.symmetry.symbol,
                             "energy_above_hull(eV/atom)": doc.energy_above_hull,
                             "structure_name": f"{name}_POSCAR", "crystal_system": name})
            df = pd.DataFrame(rows)
            df["relative_energy_to_FCC_from_DFT(eV/atom)"] = df["energy_above_hull(eV/atom)"] - df["energy_above_hull(eV/atom)"][0]
            df.to_csv(os.path.join(folder, "phases.csv"))
        if grain_boundaries:
            folder = os.path.join(out, "grain_boundaries", met)
            os.makedirs(folder, exist_ok=True)
            rows = {}
            for num, doc in enumerate(mpr.materials.grain_boundaries.search(material_ids=PHASE_IDS[met]["FCC"]), start=1):
                axis = "[" + "".join(str(x) for x in doc.rotation_axis) + "]"
                plane = "(" + "".join(str(x) for x in doc.gb_plane) + ")"
                write(os.path.join(folder, f"{num}_{doc.sigma}_{axis}_{plane}.lmp"), doc.final_structure.to_ase_atoms(),
                      format="lammps-data", force_skew=True, masses=True)
                rows[num] = {"Sigma": doc.sigma, "Type": doc.type, "Rotation axis": axis,
                             "Rotation angle": doc.rotation_angle, "GB_plane": plane,
                             "GB Energy (J/m^2)": doc.gb_energy, "Work of Separation (J/m^2)": doc.w_sep}
            pd.DataFrame(rows).T.to_csv(os.path.join(folder, "grain_data.csv"))
    return os.path.join(out, "phases", met), os.path.join(out, "grain_boundaries", met)


def input_structures(met, out):
    """4x4x4 fcc cell (strain-0 bulk EOS frame of ../data/xyz/<met>.xyz) written to <out>/POSCAR_4x4x4."""
    cell = [a for a in read(ROOT.parent / "data" / "xyz" / f"{met}.xyz", index=":")
            if a.info.get("eos_type") == "bulk" and abs(float(a.info.get("strain", 1))) < 1e-8][0]
    write(f"{out}/POSCAR_4x4x4", cell, format="vasp", direct=True, sort=True)
    return f"{out}/POSCAR_4x4x4"


# ==============================================================================
# 12. All properties: python classical_properties.py Ag [--pot table] [--out folder] [--skip ...]
# ==============================================================================
ALL = ["vacancy_energy", "elastic_constants", "eos_curves", "surface_energies", "bain_path", "phase_energy",
       "grain_boundary_energy", "adatom_scan", "phonon_band", "energy_forces"]


def run_all(met, pot_file, out, skip=()):
    """Every property of `met` with one EAM/FS table; one csv per property and summary.csv in `out`."""
    import glob
    pot, out = os.path.abspath(pot_file), os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    run = lambda name: name not in skip
    supercell = input_structures(met, out)
    e_coh, a = cohesive_energy(supercell, met, pot, workdir=out)
    summary = {"lattice_constant(A)": a, "cohesive_energy(eV/atom)": e_coh}
    unitcell = f"{out}/POSCAR_unitcell"                        # fcc unit cell at the DFT lattice constant
    write(unitcell, bulk(met, "fcc", a=read(supercell).cell.lengths()[0] / 4, cubic=True), format="vasp", direct=True)
    if run("phase_energy") or run("grain_boundary_energy"):
        phase_dir, gb_dir = get_mp_structures(met, phases=run("phase_energy"), grain_boundaries=run("grain_boundary_energy"))

    if run("vacancy_energy"):
        summary["vacancy_energy(eV)"] = vacancy_energy(supercell, met, pot, workdir=out)
    if run("elastic_constants"):
        summary.update(zip(["C11(GPa)", "C12(GPa)", "C66(GPa)"], elastic_constants(unitcell, met, pot, workdir=out)))
    if run("eos_curves"):
        eos_curves(supercell, met, pot, workdir=f"{out}/eos").to_csv(f"{out}/eos_curves_meV.csv")
    if run("surface_energies"):
        surface_energies(unitcell, met, pot, workdir=f"{out}/surface").to_csv(f"{out}/surface_energies_Jm2.csv")
    if run("bain_path"):
        pd.Series(bain_path(unitcell, met, pot, workdir=f"{out}/bain"), name="energy(eV/atom)") \
            .rename_axis("c/a").to_csv(f"{out}/bain_path.csv")
    if run("phase_energy"):
        e = {p: phase_energy(f"{phase_dir}/{p}_POSCAR", met, pot, box_relax=False, workdir=f"{out}/phases")
             for p in ("FCC", "HCP")}
        summary["E_HCP-E_FCC(eV/atom)"] = e["HCP"] - e["FCC"]
    if run("grain_boundary_energy"):
        gb = {os.path.basename(f): grain_boundary_energy(f, unitcell, met, pot, workdir=f"{out}/gb")
              for f in sorted(glob.glob(f"{gb_dir}/*.lmp"))}
        pd.Series(gb, name="GB_energy(J/m^2)").rename_axis("structure").to_csv(f"{out}/grain_boundary_energies.csv")
    if run("adatom_scan"):
        rcut = float(open(pot).readlines()[4].split()[4])          # setfl line 5: Nrho drho Nr dr rcut
        adatom_scan(met, pot, rcut=rcut, workdir=f"{out}/adatom")
    if run("phonon_band"):
        summary["phonon_band_yaml"] = phonon_band(unitcell, met, pot, workdir=f"{out}/phonon")
    if run("energy_forces"):
        energy_forces(str(ROOT.parent / "data" / "xyz" / f"{met}.xyz"), met, pot, workdir=f"{out}/energy_forces")

    s = pd.Series(summary, name=met)
    s.to_csv(f"{out}/summary.csv")
    print(s.to_string())
    print(f"results in {out}")
    return s


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="All classical properties of one metal with one EAM/FS table.")
    ap.add_argument("metal", choices=list(PHASE_IDS))
    ap.add_argument("--pot", help="EAM/FS table (default: ../data/eam_tables/SymbFM/<met>.eam.fs)")
    ap.add_argument("--out", help="output folder (default: run_<met>)")
    ap.add_argument("--skip", nargs="*", default=[], choices=ALL, help="properties to leave out")
    a = ap.parse_args()
    run_all(a.metal, a.pot or ROOT.parent / "data" / "eam_tables" / "SymbFM" / f"{a.metal}.eam.fs",
            a.out or f"run_{a.metal}", a.skip)
