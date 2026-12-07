"""MLIP properties of a single-element metal: one function per property (any MLIP in MODELS; default GRACE-2L-OAM).

Every function takes ONE structure (a file path in any format ASE reads, or an ase.Atoms)
and an ASE calculator, and returns the result. Packages: requirements.txt.

    get_calculator(model="GRACE-2L-OAM", model_path=None, device="cuda") -> ASE calculator of the chosen MLIP
    monomer_energy(met, calc)                              -> isolated-atom energy (eV)
    energy_forces(xyz_file, calc)                          -> DataFrame: DFT vs MLIP energy/forces per frame
    cohesive_energy(structure, met, calc)                  -> (E_coh (eV/atom), a (Angstrom))
    vacancy_energy(structure, calc)                        -> vacancy formation energy (eV)
    elastic_constants(structure, calc)                     -> (C11, C12, C66) (GPa)
    surface_energies(structure, calc)                      -> DataFrame: unrelaxed/relaxed (J/m^2), 13 surfaces
    bain_tetragonal(structure, calc)                       -> {c/a: energy (eV/atom)}
    phase_energy(structure, calc, box_relax=False)         -> energy (eV/atom) after relaxation (positions; + cell if box_relax)
    grain_boundary_energy(gb_structure, bulk_structure, met, calc) -> (GB energy (J/m^2), converged)
    adatom_scan(met, calc, rcut=8.3)                       -> {height (A): adatom energy (eV)}
    phonon_band(met, calc, band=PHONON_BAND)               -> path of band.yaml (ASE Phonons, 8x8x8 supercell)

Example:
    from mlip_properties import get_calculator, cohesive_energy
    calc = get_calculator()
    e_coh, a = cohesive_energy("Ag_fcc_4x4x4.vasp", "Ag", calc)
"""
import os

import numpy as np
import pandas as pd
from ase import Atoms
from ase.build import bulk, surface
from ase.io import read, write
from ase.optimize import BFGS, FIRE

try:
    from ase.filters import UnitCellFilter, ExpCellFilter
except ImportError:  # older ASE
    from ase.constraints import UnitCellFilter, ExpCellFilter


# ============================================================================
# 1. Calculator and structure input
# ============================================================================
MODEL = "GRACE-2L-OAM"   # default model; GRACE-2L-OAM_28Jan25 (downloaded and cached by tensorpotential)
SURFACES = ["100", "110", "111", "210", "211", "221", "310", "311", "320", "321", "322", "331", "332"]

# MLIPs evaluated in the paper -> (package, settings used in the paper)
MODELS = {
    "GRACE-2L-OAM": "tensorpotential, float64",
    "GRACE-1L-OAM": "tensorpotential, float64",
    "GRACE-2L-OMAT": "tensorpotential, float64 (GRACE-2L-OMAT-large-ft-AM)",
    "MACE-OMAT-0": "mace-torch, float32, mace-omat-0-medium.model",
    "MACE-MPA-0": "mace-torch, float32, mace-mpa-0-medium.model",
    "MACE-MATPES-PBE-0": "mace-torch, float32, MACE-matpes-pbe-omat-ft.model",
    "NequIP-OAM-L": "nequip, compiled model mir-group__NequIP-OAM-L__0.1.nequip.pt2",
    "NequIP-MP-L": "nequip, compiled model mir-group__NequIP-MP-L__0.1.nequip.pt2",
    "CHGNet": "chgnet",
    "7net-omat": "sevenn, with D3 dispersion",
    "7net-mf-ompa": "sevenn, with D3 dispersion",
    "7net-l3i5": "sevenn, with D3 dispersion",
}
# model used in the paper and the package it needs, for every MLIP except the default
_MODEL_USED = {
    "GRACE-1L-OAM": "GRACE-1L-OAM_2Feb25", "GRACE-2L-OMAT": "GRACE-2L-OMAT-large-ft-AM",
    "MACE-OMAT-0": "mace-omat-0-medium.model", "MACE-MPA-0": "mace-mpa-0-medium.model",
    "MACE-MATPES-PBE-0": "MACE-matpes-pbe-omat-ft.model",
    "NequIP-OAM-L": "mir-group__NequIP-OAM-L__0.1.nequip.pt2", "NequIP-MP-L": "mir-group__NequIP-MP-L__0.1.nequip.pt2",
    "CHGNet": "CHGNet 0.3.0 (included in chgnet)",
    "7net-omat": "7net-omat", "7net-mf-ompa": "7net-mf-ompa (modal mpa)", "7net-l3i5": "7net-l3i5",
}
_PACKAGE = {"GRACE": ("tensorpotential", "tensorpotential"), "MACE": ("mace", "mace-torch"),
            "NequIP": ("nequip", "nequip"), "CHGNet": ("chgnet", "chgnet"), "7net": ("sevenn", "sevenn")}


def get_calculator(model=MODEL, model_path=None, device="cuda"):
    """ASE calculator of one of the MLIPs in MODELS (settings as used in the paper).

    The default GRACE-2L-OAM is loaded by tensorpotential. For every other model nothing is downloaded:
    if its package is missing, or its model file is not given with model_path, the function stops and
    says which package to install and which model to use.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model}; choose from {list(MODELS)}")
    if model.startswith("GRACE") and device == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    if model == MODEL and not model_path:
        from tensorpotential.calculator.foundation_models import grace_fm
        return grace_fm(MODEL)
    import importlib.util
    module, package = next(v for k, v in _PACKAGE.items() if model.startswith(k))
    if importlib.util.find_spec(module) is None:
        raise SystemExit(f"{model}: install the {package} package and use the model {_MODEL_USED.get(model, model)}")
    if model != "CHGNet" and not (model_path and os.path.exists(model_path)):
        raise SystemExit(f"{model}: download the model {_MODEL_USED.get(model, model)} and give its path with --model-path")
    if model.startswith("GRACE"):
        from tensorpotential.calculator import TPCalculator
        return TPCalculator(model_path)
    if model.startswith("MACE"):
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=model_path, device=device, default_dtype="float32")
    if model.startswith("NequIP"):
        from nequip.ase import NequIPCalculator  # compiled models run only on the device they were compiled for
        return NequIPCalculator.from_compiled_model(compile_path=model_path, device=device)
    if model == "CHGNet":
        from chgnet.model.dynamics import CHGNetCalculator
        return CHGNetCalculator(device=device)
    from sevenn.calculator import SevenNetD3Calculator
    return SevenNetD3Calculator(model_path, modal="mpa", device=device)


def load_structure(structure, met=None):
    """ase.Atoms from a file (LAMMPS data files: *.lmp, *.data, lmp_file) or a copy of an ase.Atoms."""
    if isinstance(structure, Atoms):
        atoms = structure.copy()
    elif str(structure).endswith((".lmp", ".data")) or os.path.basename(str(structure)) == "lmp_file":
        atoms = read(structure, format="lammps-data", style="atomic")
    else:
        atoms = read(structure)
    if met is not None:
        atoms.set_chemical_symbols([met] * len(atoms))
    atoms.calc = None
    return atoms


# ============================================================================
# 2. Monomer and energies/forces on the DFT dataset
# ============================================================================
def monomer_energy(met, calc):
    """Energy (eV) of one atom in a 100 A non-periodic box."""
    L = 100.0
    atoms = Atoms(symbols=[met], positions=[(L / 2, L / 2, L / 2)], cell=[L, L, L], pbc=(False, False, False))
    atoms.calc = calc
    return atoms.get_potential_energy()


def energy_forces(xyz_file, calc):
    """Raw DFT and MLIP energies (E/N, eV/atom) and forces for every structure of xyz_file
    (data/xyz/<met>.xyz: frame 0 = monomer, skipped; then the train/test structures)."""
    frames = read(xyz_file, index=":")
    assert frames[0].info.get("config_type") == "monomer"
    met = frames[0].get_chemical_symbols()[0]
    rows = {}
    for q, atoms in enumerate(frames[1:]):
        n = len(atoms)
        ref_E, ref_F, pos = atoms.get_potential_energy() / n, atoms.get_forces(), atoms.get_positions()
        atoms.calc = calc
        E, F = atoms.get_potential_energy(), atoms.get_forces()
        cols, fcols = ["x", "y", "z"], ["fx", "fy", "fz"]
        rows[q] = {
            "metal": met, "frame": q + 1, "config_type": atoms.info.get("config_type"), "split": atoms.info.get("split"),
            "ref_energy": ref_E, "pred_energy": E / n,
            "ref_forces": str(pd.concat([pd.DataFrame(pos, columns=cols), pd.DataFrame(ref_F, columns=fcols)], axis=1).to_dict()),
            "pred_forces": str(pd.concat([pd.DataFrame(pos, columns=cols), pd.DataFrame(F, columns=fcols)], axis=1).to_dict()),
        }
    return pd.DataFrame(rows).T


# ============================================================================
# 3. Cohesive energy, lattice constant and vacancy (fcc cell, e.g. 4x4x4 = 256 atoms)
# ============================================================================
def _relaxed_cell(structure, calc):
    atoms = load_structure(structure)
    atoms.calc = calc
    BFGS(UnitCellFilter(atoms), logfile=None).run(fmax=0.001)
    return atoms


def cohesive_energy(structure, met, calc, ncell=4):
    """Box-relaxed fcc cell -> (cohesive energy (eV/atom) = E/N - monomer, lattice constant = box length / ncell)."""
    atoms = _relaxed_cell(structure, calc)
    return float(atoms.get_potential_energy()) / len(atoms) - monomer_energy(met, calc), atoms.cell[0][0] / ncell


def vacancy_energy(structure, calc, index=0):
    """Vacancy formation energy (eV) = E_vac - (N-1)/N * E_bulk; box-relaxed bulk, then positions and cell relaxed."""
    atoms = load_structure(structure)
    atoms.calc = calc
    BFGS(UnitCellFilter(atoms), logfile=None).run(fmax=0.001, steps=2000)
    n, e_bulk = len(atoms), float(atoms.get_potential_energy())
    vac = atoms.copy()
    del vac[index]
    vac.calc = calc
    BFGS(UnitCellFilter(vac), logfile=None).run(fmax=0.001, steps=2000)
    return float(vac.get_potential_energy()) - e_bulk * (n - 1) / n


# ============================================================================
# 4. Elastic constants (central-difference stress-strain, fcc unit cell)
# ============================================================================
def _voigt_to_strain(eps):
    return np.array([[eps[0], eps[5] / 2.0, eps[4] / 2.0],
                     [eps[5] / 2.0, eps[1], eps[3] / 2.0],
                     [eps[4] / 2.0, eps[3] / 2.0, eps[2]]])


def _relax_positions(atoms, fmax=1e-3):
    BFGS(atoms, logfile=None).run(fmax=fmax)
    return atoms


def elastic_constants(structure, calc, delta=1e-3, fmax=1e-3):
    """(C11, C12, C66) in GPa of the box-relaxed cell."""
    ref = _relaxed_cell(structure, calc)
    _relax_positions(ref, fmax=fmax)
    C = np.zeros((6, 6))
    for j in range(6):
        eps = np.zeros(6)
        eps[j] = delta
        sig = []
        for s in (eps, -eps):
            a = ref.copy()
            a.set_cell((np.eye(3) + _voigt_to_strain(s)) @ ref.get_cell(), scale_atoms=True)
            a.calc = calc
            _relax_positions(a, fmax=fmax)
            sig.append(np.array(a.get_stress(voigt=True)))
        C[:, j] = (sig[0] - sig[1]) / (2.0 * delta)
    C = C * 160.21766208
    return C[0, 0], C[0, 1], C[5, 5]


# ============================================================================
# 5. Surface energies (fcc unit cell, 15-layer slabs, 20 A vacuum)
# ============================================================================
def surface_energies(structure, calc, indices=SURFACES, layers=15, vacuum=20, outdir=None):
    """Unrelaxed and relaxed surface energies (J/m^2) of the box-relaxed unit cell;
    slabs are written to outdir if given."""
    atoms = _relaxed_cell(structure, calc)
    energy_bulk = float(atoms.get_potential_energy()) / len(atoms)
    unmin, relaxed = {}, {}
    for row in indices:
        slab = surface(lattice=atoms, indices=tuple(int(x) for x in row), layers=layers, vacuum=vacuum)
        slab.calc = calc
        area, number = slab.cell.areas()[2], len(slab)
        unmin[row] = number * 16.02176565 * (float(slab.get_potential_energy()) / number - energy_bulk) / (2 * area)
        if outdir:
            write(f"{outdir}/{row}_unmin.lmp", slab, format="lammps-data", atom_style="atomic", force_skew=True)
        BFGS(slab, logfile=None).run(fmax=0.001)
        relaxed[row] = number * 16.02176565 * (float(slab.get_potential_energy()) / number - energy_bulk) / (2 * area)
        if outdir:
            write(f"{outdir}/{row}_min.lmp", slab, format="lammps-data", atom_style="atomic", force_skew=True)
    return pd.DataFrame({"unmin": unmin, "min": relaxed})


# ============================================================================
# 6. Bain paths and phase energies
# ============================================================================
def bain_tetragonal(structure, calc, ca_list=None):
    """Tetragonal Bain path {c/a: energy (eV/atom)} at the volume of the box-relaxed fcc cell (3x3x3 repeat)."""
    if ca_list is None:
        ca_list = np.linspace(0.6, 1.1, 501)
    atoms = _relaxed_cell(structure, calc).repeat((3, 3, 3))
    atoms.calc = calc
    V0, Nat, energies = atoms.get_volume(), len(atoms), {}
    for ca in ca_list:
        a = (V0 / ca) ** (1.0 / 3.0)
        atoms.set_cell([[a, 0, 0], [0, a, 0], [0, 0, V0 / a ** 2]], scale_atoms=True)
        BFGS(atoms, logfile=None).run(fmax=0.001)
        energies[round(ca, 3)] = atoms.get_potential_energy() / Nat
    return energies



def adatom_scan(met, calc, rcut=8.3, out_csv=None):
    """Adatom energy (eV) vs height (A) above the centre top site of a relaxed 5x6x10 (111) slab."""
    from ase.build import fcc111, add_adsorbate
    cub = bulk(met, "fcc", cubic=True)
    cub.calc = calc
    BFGS(UnitCellFilter(cub, scalar_pressure=0.0), logfile=None).run(fmax=0.001)
    slab = fcc111(met, a=cub.cell[0, 0], size=(5, 6, 10), vacuum=10.0, orthogonal=True)
    slab.calc = calc
    BFGS(slab, logfile=None).run(fmax=0.001)
    e_slab, e_mon = slab.get_potential_energy(), monomer_energy(met, calc)
    pos, cell = slab.get_positions(), slab.get_cell()
    top = pos[pos[:, 2] > pos[:, 2].max() - 1.0]
    site = tuple(top[np.argmin((top[:, 0] - cell[0, 0] / 2) ** 2 + (top[:, 1] - cell[1, 1] / 2) ** 2), :2])

    def energy(h):
        s = slab.copy()
        s.calc = calc
        add_adsorbate(s, met, height=h, position=site)
        return s.get_potential_energy() - e_slab - e_mon

    out = {h: energy(h) for h in [round(x, 1) for x in np.arange(round(rcut * 0.21, 1), rcut, 0.1)]}
    h0 = min(out, key=out.get)
    out.update({h: energy(h) for h in [round(x, 3) for x in np.arange(h0 - 0.05, h0 + 0.052, 0.002)]})
    out = dict(sorted(out.items()))
    if out_csv:
        pd.DataFrame(list(out.items()), columns=["Height", "Energy"]).to_csv(out_csv, index=False)
    return out


PHONON_BAND = "1 1 1   1/2 1/2 1   1/2 1/4 3/4   1/2 1/2 1   3/8 3/8 3/4   0 0 0   1/2 1/2 1/2   5/8 1/4 5/8"  # G X W X K G L U


def phonon_band(met, calc, band=PHONON_BAND, band_points=102, outdir="phonon", supercell=8, delta=0.01):
    """Phonon band structure (ASE Phonons, NxNxN supercell) along `band`; writes and returns <outdir>/band.yaml.
    Displacement forces are cached in <outdir> and reused on a rerun: use a new outdir for a new model or setting."""
    import math
    from fractions import Fraction
    from ase.phonons import Phonons
    from ase.dft.kpoints import BandPath
    from ase.units import _e, _hplanck
    atoms = bulk(met, "fcc", a=5.0 if met == "Pb" else 3.75)
    atoms.calc = calc
    BFGS(ExpCellFilter(atoms), logfile=None).run(fmax=1e-4)
    outdir = os.path.abspath(outdir) + "/"
    os.makedirs(outdir, exist_ok=True)
    ph = Phonons(atoms, calc, supercell=(supercell,) * 3, delta=delta, name=outdir)
    ph.run()
    ph.read(acoustic=True)
    kpts = np.array([float(Fraction(x)) for x in band.split()]).reshape(-1, 3)
    labels = [f"P{i}" for i in range(len(kpts))]
    segs = [np.linspace(kpts[i], kpts[i + 1], band_points, endpoint=(i == len(kpts) - 2)) for i in range(len(kpts) - 1)]
    qpoints = np.vstack([s if i == len(segs) - 1 else s[:-1] for i, s in enumerate(segs)])
    path = BandPath(atoms.cell, kpts=qpoints, special_points=dict(zip(labels, kpts)))
    qpoints, dist = path.kpts, path.get_linear_kpoint_axis()[0] / (2 * math.pi)
    band = os.path.join(outdir, "band.yaml")
    with open(band, "w") as f:
        f.write(f"nqpoint: {len(qpoints)}\nnpath: 1\nnatom: {len(atoms)}\nlattice:\n")
        for v in atoms.cell:
            f.write(f"- [ {v[0]:12.7f}, {v[1]:12.7f}, {v[2]:12.7f} ]\n")
        f.write("phonon:\n")
        freqs = ph.band_structure(qpoints, verbose=False) * _e / _hplanck / 1e12   # eV -> THz
        for q, d, fq in zip(qpoints, dist, freqs):
            f.write("- q-position: [ {:10.7f}, {:10.7f}, {:10.7f} ]\n".format(*q))
            f.write(f"  distance:    {d:10.7f}\n  band:\n")
            for i, fr in enumerate(fq):
                f.write(f"  - # : {i + 1}\n    frequency:    {fr:12.10f}\n")
    return band


def phase_energy(structure, calc, box_relax=False, out_file=None):
    """Energy (eV/atom) of a crystal structure after relaxing the atom positions (default)
    or positions and cell (box_relax=True, ExpCellFilter); BFGS fmax 1e-6, 1000 steps.
    The relaxed structure is written to out_file if given."""
    atoms = load_structure(structure)
    atoms.calc = calc
    BFGS(ExpCellFilter(atoms) if box_relax else atoms, logfile=None).run(fmax=1e-6, steps=1000)
    if out_file:
        write(out_file, atoms, format="lammps-data", force_skew=True, masses=True)
    return atoms.get_potential_energy() / len(atoms)


# ============================================================================
# 7. Grain-boundary energy
# ============================================================================
def grain_boundary_energy(gb_structure, bulk_structure, met, calc, out_file=None):
    """GB energy (J/m^2) = (E_gb - N * e_bulk) / (2 * area), and whether the GB relaxation converged.

    Bulk: positions and cell relaxed (BFGS + UnitCellFilter, fmax 1e-3).
    GB: FIRE on positions (fmax 1e-4), then BFGS on positions and cell lengths
    (UnitCellFilter, mask 1,1,1,0,0,0; fmax 1e-4, repeated with fmax 1e-3 if not converged).
    The relaxed GB is written to out_file (default <gb name>_rel.lmp) and the area is taken from it.
    """
    bulk_atoms = _relaxed_cell(bulk_structure, calc)
    e_bulk = bulk_atoms.get_potential_energy() / len(bulk_atoms)

    atoms = load_structure(gb_structure, met)
    atoms.calc = calc
    FIRE(atoms, logfile=None).run(fmax=1e-4, steps=1000)

    def relax_cell_lengths(fmax, steps):
        cell_filter = UnitCellFilter(atoms, mask=[1, 1, 1, 0, 0, 0], cell_factor=600.0)
        return BFGS(cell_filter, logfile=None, maxstep=0.2).run(fmax=fmax, steps=steps)

    converged = relax_cell_lengths(1e-4, 2000) or relax_cell_lengths(1e-3, 1000)

    out_file = out_file or os.path.splitext(os.path.basename(str(gb_structure)))[0] + "_rel.lmp"
    write(out_file, atoms, format="lammps-data", force_skew=True, masses=True)
    cell = read(out_file, format="lammps-data", style="atomic").get_cell()
    area = np.linalg.norm(np.cross(cell[0], cell[1]))
    e_gb = atoms.get_potential_energy() / len(atoms)
    return 16.02177 * (e_gb - e_bulk) * len(atoms) / (2 * area), bool(converged)


# ============================================================================
# 8. All properties: python mlip_properties.py Ag [--out folder] [--skip ...]
#    (input structures and Materials Project download from classical_properties.py)
# ============================================================================
ALL = ["vacancy_energy", "elastic_constants", "surface_energies", "bain_tetragonal", "phase_energy",
       "grain_boundary_energy", "adatom_scan", "phonon_band", "energy_forces"]


def run_all(met, calc, out, skip=()):
    """Every property of `met` with the MLIP calculator `calc`; one csv per property and summary.csv in `out`."""
    import glob
    from classical_properties import get_mp_structures, input_structures, ROOT
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    run = lambda name: name not in skip
    supercell = input_structures(met, out)
    e_coh, a = cohesive_energy(supercell, met, calc)
    summary = {"lattice_constant(A)": a, "cohesive_energy(eV/atom)": e_coh}
    unitcell = f"{out}/POSCAR_unitcell"
    write(unitcell, bulk(met, "fcc", a=a, cubic=True), format="vasp", direct=True)
    if run("phase_energy") or run("grain_boundary_energy"):
        phase_dir, gb_dir = get_mp_structures(met, phases=run("phase_energy"), grain_boundaries=run("grain_boundary_energy"))

    if run("vacancy_energy"):
        summary["vacancy_energy(eV)"] = vacancy_energy(supercell, calc)
    if run("elastic_constants"):
        summary.update(zip(["C11(GPa)", "C12(GPa)", "C66(GPa)"], elastic_constants(unitcell, calc)))
    if run("surface_energies"):
        os.makedirs(f"{out}/surface", exist_ok=True)
        surface_energies(unitcell, calc, outdir=f"{out}/surface").to_csv(f"{out}/surface_energies_Jm2.csv")
    if run("bain_tetragonal"):
        pd.Series(bain_tetragonal(unitcell, calc), name="energy(eV/atom)").rename_axis("c/a").to_csv(f"{out}/bain_path.csv")
    if run("phase_energy"):
        e = {p: phase_energy(f"{phase_dir}/{p}_POSCAR", calc) for p in ("FCC", "HCP")}   # positions only (box_relax=False)
        summary["E_HCP-E_FCC(eV/atom)"] = e["HCP"] - e["FCC"]
    if run("grain_boundary_energy"):
        os.makedirs(f"{out}/gb", exist_ok=True)
        gb = {os.path.basename(f): grain_boundary_energy(f, supercell, met, calc,
                                                         out_file=f"{out}/gb/{os.path.basename(f)[:-4]}_rel.lmp")[0]
              for f in sorted(glob.glob(f"{gb_dir}/*.lmp"))}
        pd.Series(gb, name="GB_energy(J/m^2)").rename_axis("structure").to_csv(f"{out}/grain_boundary_energies.csv")
    if run("adatom_scan"):
        adatom_scan(met, calc, out_csv=f"{out}/{met}_adatom_data.csv")
    if run("phonon_band"):
        summary["phonon_band_yaml"] = phonon_band(met, calc, outdir=f"{out}/phonon")
    if run("energy_forces"):
        energy_forces(str(ROOT.parent / "data" / "xyz" / f"{met}.xyz"), calc).to_csv(f"{out}/energy_forces.csv")

    s = pd.Series(summary, name=met)
    s.to_csv(f"{out}/summary.csv")
    print(s.to_string())
    print(f"results in {out}")
    return s


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="All MLIP properties of one metal.")
    ap.add_argument("metal")
    ap.add_argument("--model", default=MODEL, choices=list(MODELS), help="MLIP (default: GRACE-2L-OAM)")
    ap.add_argument("--model-path", default=None, help="model file/folder (all models except the default GRACE-2L-OAM and CHGNet)")
    ap.add_argument("--device", default="cuda", help="cuda (default) or cpu")
    ap.add_argument("--out", help="output folder (default: run_<met>_<model>)")
    ap.add_argument("--skip", nargs="*", default=[], choices=ALL, help="properties to leave out")
    a = ap.parse_args()
    run_all(a.metal, get_calculator(a.model, a.model_path, a.device), a.out or f"run_{a.metal}_{a.model}", a.skip)
