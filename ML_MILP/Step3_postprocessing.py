"""
Example for Optimization 1 (unconstrained case), can be adapted to constrained versions

"""

import numpy as np
import pickle
import torch
from sklearn.preprocessing import StandardScaler
from pep_des.utils import *
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


# %% Inputs
name="example_results"

# %% Load & Select Exploit

objectives= np.load(f"./results_example/obj_{name}.npy")
sequences=np.load(f"./results_example/seq_{name}.npy")
objectives = np.delete(objectives,np.where(np.char.find(sequences,["XXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"])==0),0)
sequences = np.delete(sequences,np.where(np.char.find(sequences,["XXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"])==0),0)

with open(r"./trained_models/example_trained_model.pkl", "rb") as input_file:
    tt = pickle.load(input_file)
dl = tt["loader"]
x, y = dl.get_data()

obj = np.delete(objectives,np.isnan(objectives)[:,0],0)
seq = np.delete(sequences,np.isnan(objectives)[:,0],0)


obj_filtered_selected = well_spaced_points(obj[:,1:], 25).data
seq_filtered_selected = seq[[np.where(obj[:,1:] == obj_filtered_selected[i])[0][0] for i in range(len(obj_filtered_selected))]]


# %% Load & Select Explore


sequences_explore=np.load(f"./results_example/sequences_exp_{name}.npy")
objectives_explore=np.load(f"./results_example/objectives_exp_{name}.npy")
obj_exp = np.delete(objectives_explore,np.isnan(objectives_explore)[:,0],0)
seq_exp = np.delete(sequences_explore,np.isnan(objectives_explore)[:,0],0)
obj_exp = np.delete(objectives_explore,np.where(np.char.find(sequences_explore,["XXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"])==0),0)
seq_exp = np.delete(sequences_explore,np.where(np.char.find(sequences_explore,["XXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"])==0),0)


exploration_points = well_spaced_points(obj_exp[:,1:], 75).data
exploration_sequences = seq_exp[[np.where(obj_exp[:,1:] == exploration_points[i])[0][0] for i in range(len(exploration_points))]]

# %% Plotting

plt.figure()
plt.plot(obj_filtered_selected[:,0],obj_filtered_selected[:,1],"o", alpha=0.6, label="Pareto Front", markersize=6.5)
plt.plot(exploration_points[:,0],exploration_points[:,1],"^", alpha=1, label="Selected Exploration", markersize=5)
plt.plot(y[:,0],y[:,1],"o", label="Simulations", markersize=2)
plt.legend()
plt.xlabel("Dense Phase Concentration [g/mL]")
plt.ylabel(r"log(Gamma)")
#plt.xlim(-10)
#plt.ylim(-5,7.5)
plt.tight_layout()
#plt.savefig("Pareto_nodelim_obtained.png",dpi=300)
plt.show()


# %% Input for MD part

it_seq = np.hstack((seq_filtered_selected, exploration_sequences))
it_obj = np.vstack((obj_filtered_selected, exploration_points))

with open("Next_iteration_sequences.txt", 'w') as file:
    for i, string in enumerate(it_seq, start=1):
        file.write(f"Iter_X_{i}: {string}\n")


