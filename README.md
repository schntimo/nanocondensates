## Engineering nanocondensate formation through sequence composition and patterning
All code and input files for the molecular dynamics (MD) simulations, machine learning (ML), and mixed-integer linear programming (MILP) performed in the study. 

### Contents
| Path | Contents |
|------|----------|
| `MD_files/` | all LAMMPS/GROMACS input files + Python preprocessing/postprocessing scripts + Simulation results |
| `ML_MILP/` | Example active learning iteration |

### Key dependencies

 * LAMMPS version 2nd of August 2023
 * GROMACS 2021.4
 * Python 3.11.6 (Key dependencies: pytorch 2.3.1, scikit-learn 1.5.1, pyomo 6.7.3, omlt 1.1, mdanalysis 2.9.0)
 * Gurobi 11.0.3
 
### Instructions
The folder `MD_files` contains the inputs and results of the molecular simulations performed in this study. 

The `ML_MILP` folder contains all code for a single iteration of the active learning loop using example data. This includes:  
- training the surrogate model (`ML_MILP/Step1_train_ANN.py`)  
- identifying optimal sequences (`ML_MILP/Step2_MILP.slurm`), sequence constraints can be specified
- postprocessing example (`ML_MILP/Step3_postprocessing.py`), which generates a new list of sequences to be passed to the molecular dynamics simulations, producing data for the next iteration.

The required Python packages can be installed with the following command (runtime ~1 min):  

`pip install torch==2.3.1 scikit-learn==1.5.1 pyomo==6.7.3 omlt==1.1 numpy==1.26.4 matplotlib==3.9.0 onnx==1.16.1`

Execution time for most scripts is short, an exception is `ML_MILP/Step1_train_ANN.py`, which takes ~10 min. Scripts have been validated on Windows 11.

Molecular dynamics simulations and `ML_MILP/Step2_MILP.slurm` should be run on a cluster. In addition to the Python setup, [LAMMPS](https://docs.lammps.org/Manual.html) and [Gurobi](https://www.gurobi.com/) must be installed. Execution of a slab coexistence simulation takes ~48 h (2 cores each), and MILP optimization for the provided example data `ML_MILP/Step2_MILP.dat` takes multiple hours (32 cores). Scripts have been tested on the Euler computing cluster at ETH Zurich (Ubuntu 22.04).

