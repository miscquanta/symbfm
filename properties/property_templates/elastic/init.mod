# NOTE: This script can be modified for different atomic structures, 
# units, etc. See in.elastic for more info.
#
# Define the finite deformation size. Try several values of this
# variable to verify that results do not depend on it.

variable up equal 1.0e-6
 
# Define the amount of random jiggle for atoms
# This prevents atoms from staying on saddle points

variable atomjiggle equal 1.0e-5

# metal units, elastic constants in eV/A^3
#units		metal
#variable cfac equal 6.2414e-7
#variable cunits string eV/A^3
#metal units, elastic constants in GPa

units		metal
variable cfac equal 1.0e-4
variable cunits string GPa

variable etol equal 1.0e-6 
variable ftol equal 1.0e-8
variable maxiter equal 10000
variable maxeval equal 10000
variable dmax equal 1.0e-2
variable mass1 equal ${des_mass}  

boundary	p p p
read_data   ${des_file}

