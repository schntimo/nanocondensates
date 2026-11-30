#!/bin/bas

# enter sequence in fasta file

# (1) Create topology using polyply from FASTA sequence
module load stack/2024-06 gcc/12.2.0 openmpi/4.1.6 gromacs/2021.4 python
source ~/MARTINI/myenv/bin/activate
polyply gen_params -name pep -f Martini3-IDP_Poplyply.ff -seqf seq.fasta -o pep.itp

# (2) Create chain using random walk
polyply gen_coords -p topol_single.top -box 100 100 100 -o chain_raw.gro 
gmx_mpi editconf -f chain_raw.gro -c -o chain.gro # (check if chain is not split)
deactivate

# (3) Compact & run single chain
gmx_mpi grompp -p topol_single.top -f minimization.mdp -c chain.gro -o minimization-vac.tpr
gmx_mpi mdrun -deffnm minimization-vac -v

gmx_mpi grompp -p topol_single.top -c minimization-vac.gro -f compaction.mdp -o compact.tpr
gmx_mpi mdrun -deffnm compact -v -rdd 1.5

# (4) Create slab 
gmx_mpi editconf -f compact.gro -center 0 0 0 -o compact_center.gro
gmx_mpi editconf -f compact_center.gro -o box_dense_init.gro -box 11.3 11.3 55    # (MATCH X/Y DIMENSION WITH LAMMPS SIMULATIONS, z tight if possible)
gmx_mpi insert-molecules -f box_dense_init.gro -ci compact_center.gro -nmol 324 -try 1000000 -radius 0.21 -o box_dense_no_water.gro  	# (INSERT N-1)
gmx_mpi solvate -cp box_dense_no_water.gro -cs water.gro -radius 0.21 -o box_dense_with_water.gro -p topol_slab.top -maxsol 6000

# (5) Launch job for rest
sbatch -A es_chab job_script_run.txt

