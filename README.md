# Symbolic EAM foundation potentials: data and code

Data and code for the symbolic foundation potentials (SymbFM, SymbFM-TL) of ten fcc metals: Ag, Al, Au, Cu, Ir, Ni, Pb, Pd, Pt, Rh.

Requires Python 3.11; install the packages with pip install \-r requirements.txt.

## Training data

`data/xyz/<met>.xyz`

DFT data of each metal in extended xyz format.

- Frame 0: monomer/isolated\_atom, `config_type=monomer`.  
- Other frames: every training and test structures  
  - `split`: `train` or `test`  
  - `config_type`: `bulk`, `EOS` or `surface`  
  - EOS frames: `eos_type` (`tensile`, `bulk`, `shear`) and `strain`  
  - surface frames: `miller_index`

## Symbolic foundation potentials

`data/eam_tables/`

Final EAM/FS tables (LAMMPS setfl format):

- `SymbFM/<met>.eam.fs`: symbolic foundation-model potentials, random-initialization route  
- `SymbFM-TL/<met>.eam.fs`: symbolic foundation-model potentials, transfer-learning route

LAMMPS usage:

```
pair_style  eam/fs
pair_coeff  * * Ag.eam.fs Ag
```

## Workflow

### Gradient-descent fitting

`fitting/`

- `make_npz.py`: converts the xyz data into training and test npz files  
- `RunGD.py`: runs the gradient-descent fit  
- `NNetCalc.py`: loss function, activation functions and optimiser  
- `Parameters.dat`: starting parameters for Ag example  
- `FF_LJTS_Model.py`, `NetSetUp.py`, `symbolic_network.py`, `functions.py`, `pretty_print.py`: symbolic network model, adapted from [SymbNet](https://github.com/mrnucleation/SymbNet)

### EAM/FS table creation

`eam_table_creation/`

- `write_equations.py`: writes the fitted equations  
- `make_eam_tables.py`: tabulates the equations as LAMMPS EAM/FS tables

### Greedy pruning

`greedy_pruning/`

- `greedy_pruning.py`: reduces the per-metal equations (SymbR\_equations.csv) to one common form

### Property evaluation

`properties/`

- `classical_properties.py`: properties of an EAM/FS table (LAMMPS)  
- `mlip_properties.py`: properties of an MLIP (ASE)

### Run the workflow with Ag example

```
bash run.sh
```

## Properties

One script per potential type classical/MLIP

```
python classical_properties.py Ag --pot ../data/eam_tables/SymbFM/Ag.eam.fs   # EAM/FS table, LAMMPS
python mlip_properties.py Ag                                               # MLIP (GRACE-2L-OAM), ASE
```

Property functions:

| Function | Returns |
| :---- | :---- |
| `cohesive_energy` | cohesive energy (eV/atom) and lattice constant (Å) |
| `vacancy_energy` | vacancy formation energy (eV) |
| `elastic_constants` | elastic constants C11, C12, C44 (GPa) |
| `eos_curves` | tensile, bulk and shear energy (meV/atom) vs strain (%) (EAM/FS only) |
| `surface_energies` | surface energies (J/m²) of 13 facets, unrelaxed and relaxed |
| `bain_path` (`bain_tetragonal` for MLIP) | energy (eV/atom) vs c/a along the tetragonal Bain path |
| `phase_energy` | energy (eV/atom) of a relaxed crystal phase |
| `grain_boundary_energy` | grain-boundary energy (J/m²) |
| `adatom_scan` | adatom energy (eV) vs height above the surface (Å) |
| `phonon_band` | phonon band structure (`band.yaml`) |
| `energy_forces` | DFT and model energies and forces for every frame of `data/xyz/<met>.xyz` |
| `get_mp_structures` | Materials Project phase and grain-boundary structure files |

The phase and grain-boundary structures come from the Materials Project (A. Jain et al., APL Mater. 1, 011002 (2013); H. Zheng et al., Acta Mater. 186, 40 (2020)) and are downloaded with a free API key, entered at `API_KEY = ""` in `properties/classical_properties.py`. The results were verified with Materials Project database version 2026.09.28 (accessed 30 November 2026).

MLIPs used in the paper, by floating-point precision:

- float64: GRACE-2L-OAM, GRACE-1L-OAM, GRACE-2L-OMAT  
- float32: MACE-OMAT-0, MACE-MPA-0, MACE-MATPES-PBE-0, NequIP-OAM-L, NequIP-MP-L, 7net-omat, 7net-mf-ompa, 7net-l3i5, CHGNet

## Templates (properties/property\_templates/)

- `elastic/`: LAMMPS input for elastic constants (used by function `elastic_constants`)  
- `phonon/`: LAMMPS and phonopy input for the phonon band structure (used by function `phonon_band`)  
- `melting/`: LAMMPS input for the melting point by two-phase coexistence  
- `thermal_expansion/`: LAMMPS input for the thermal expansion coefficient