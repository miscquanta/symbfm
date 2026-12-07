#!/bin/bash
# Full workflow for Ag, in order: bash run.sh (from the repository folder)
set -e
cd "$(dirname "$0")"

cd fitting
python make_npz.py Ag --out .                        # 1. npz files from data/xyz/Ag.xyz
python RunGD.py                                      # 2. GD fit -> GD_outset.dat

cd ../eam_table_creation
python write_equations.py ../fitting/GD_outset.dat   # 3. equations -> equations.txt
python make_eam_tables.py                            # 4. EAM/FS table -> eam_tables/Ag.eam.fs

cd ../greedy_pruning
python greedy_pruning.py                             # 5. common form of the ten metals -> pruning_output/

cd ../properties
python classical_properties.py Ag --pot ../eam_table_creation/eam_tables/Ag.eam.fs   # 6. all properties -> run_Ag/
