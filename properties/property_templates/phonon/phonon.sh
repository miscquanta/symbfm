
atomsk POSCAR lmp <<< "y"
mv POSCAR POSCAR_unitcell
lmp -in in-min.lammps
phonopy --lammps -c after_min.data -d --dim ${des_dim} 
lmp -in in.lammps 
phonopy -f force.1 
phonopy --dim="${des_dim}" --pa="${des_pa}" band.conf
