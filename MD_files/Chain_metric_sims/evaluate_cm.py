
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import matplotlib
import matplotlib.colors as mcolors
import pandas as pd

import MDAnalysis as mda
from MDAnalysis.analysis import distances

from pathlib import Path

from tqdm import tqdm 


# %% Inputs

folder_sims = './Two_chain_B'
out_file = './cm_metrics_B.pkl'

cm_cutoff = 10  # Angstroms

n_ver = 3
n_sims = 34+1

plotting = True


# %% Get folders 

all_folders = [folder_sims + f'/seq_{idx}' for idx in range(n_sims)]
sim_names = [f'seq_{idx}' for idx in range(n_sims)]


# %% Analysis code

cm_mean_mean = np.zeros([np.size(all_folders)])
cm_mean_SD = np.zeros([np.size(all_folders)])
cm_mean_SEM = np.zeros([np.size(all_folders)])
cm_var_mean = np.zeros([np.size(all_folders)])
cm_var_SD = np.zeros([np.size(all_folders)])
cm_var_SEM = np.zeros([np.size(all_folders)])

for i_seq, path in enumerate(all_folders):
    
    values_cm_mean = []
    values_cm_var = []
    
    for version in range(1, n_ver+1):
        
        top = path + f'/V{version}/struct.dat'
        traj = path + f'/V{version}/result.lammpstrj'
        
        u = mda.Universe(top, traj, topology_format="DATA", format="LAMMPSDUMP") 
        
        pep1 = u.select_atoms("id 1-30")
        pep2 = u.select_atoms("id 31-60")

        # get contact maps
        cms = []
        for ts in tqdm(u.trajectory):
            
            dist_arr = distances.distance_array(pep1.atoms.unwrap(), pep2.atoms.unwrap())
            cm = dist_arr < cm_cutoff
            cms.append(cm)            
        
        cm_traj = np.mean(cms, axis=0)
        
        if plotting:
            fig, ax = plt.subplots()
            im = ax.imshow(cm_traj, origin='upper')
            ax.invert_yaxis()
            
            # add residue ID labels to axes
            tick_interval = 0.2
            
            # add figure labels and titles
            plt.ylabel('res #')
            plt.xlabel('res #')
            plt.title(f'Contact map seq {i_seq} v{version}')
            
            # colorbar
            cbar = fig.colorbar(im)
            cbar.ax.set_ylabel('Contact probability')
            plt.show()
        
        values_cm_mean.append(np.mean(cm_traj))
        values_cm_var.append(np.var(cm_traj))
        
    
    cm_mean_mean[i_seq] = np.mean(values_cm_mean)
    cm_mean_SD[i_seq] = np.std(values_cm_mean)
    cm_mean_SEM[i_seq] = np.std(values_cm_mean)/len(values_cm_mean)**0.5  
    cm_var_mean[i_seq] = np.mean(values_cm_var)
    cm_var_SD[i_seq] = np.std(values_cm_var)
    cm_var_SEM[i_seq] = np.std(values_cm_var)/len(values_cm_var)**0.5  

         
df_out = pd.DataFrame({
    "sim_name": sim_names,
    "cm_mean_mean": cm_mean_mean,
    "cm_mean_sd": cm_mean_SD,
    "cm_mean_SEM": cm_mean_SEM,
    "cm_var_mean": cm_var_mean,
    "cm_var_sd": cm_var_SD,
    "cm_var_SEM": cm_var_SEM,
    })

df_out.to_pickle(out_file)
     

