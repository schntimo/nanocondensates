#!/bin/bash

#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH --time=23:58:00
#SBATCH --job-name="MILP"
#SBATCH --mem-per-cpu=4096

constraints=unconstrained # Valid options: "unconstrained" (Optimization 1), "max_5_aro" (Optimization 2), "composition" (Optimization 3 - specify composition in pep_des/lin_prog/phase_fixed_comp.py)

module load stack/2024-06 gcc/12.2.0 python/3.11.6 gurobi/11.0.3
source python_env/bin/activate

python ./run_MILP.py --no-explore  --n_steps=50 --n_threads=32 --output_name=example_results --constraints ${constraints}

if [[ "$constraints" == "unconstrained" || "$constraints" == "max_5_aro" ]]; then
    python ./run_MILP.py --explore --n_steps=150 --n_threads=32 --output_name=example_results --constraints ${constraints}
fi

