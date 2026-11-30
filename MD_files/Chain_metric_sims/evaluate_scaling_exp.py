
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import matplotlib
import matplotlib.colors as mcolors
import pandas as pd

import MDAnalysis as mda

from pathlib import Path

from tqdm import tqdm 


# %% Inputs

folder_sims = './Single_chain_B'
out_file = './scaling_exp_B.pkl'

n_ver = 3
n_sims = 34+1

plotting = True


# %% Get folders 

all_folders = [folder_sims + f'/seq_{idx}' for idx in range(n_sims)]
sim_names = [f'seq_{idx}' for idx in range(n_sims)]


# %% Analysis code

v_mean = np.zeros([np.size(all_folders)])
v_SD = np.zeros([np.size(all_folders)])
v_SEM = np.zeros([np.size(all_folders)])

for i_seq, path in enumerate(all_folders):
    
    values_v = []
    
    for version in range(1, n_ver+1):
        
        top = path + f'/V{version}/struct.dat'
        traj = path + f'/V{version}/result.lammpstrj'
        
        u = mda.Universe(top, traj, topology_format="DATA", format="LAMMPSDUMP") 
        
        sel = u.select_atoms("all")
        
        # get coordinates
        coords = []
        for ts in u.trajectory:
            coords.append(u.atoms.unwrap().copy())
        coords = np.asarray(coords)
        
        seq_sep = []
        Rij = []
        for i in tqdm(range(len(sel))):
            for j in range(i, len(sel)):
                rij2 = np.sum((coords[:, i, :] - coords[:, j, :])**2, axis=1)
                r2_mean = np.mean(rij2)

                seq_sep.append(j - i)
                Rij.append(np.sqrt(r2_mean))

        seq_sep = np.asarray(seq_sep)
        Rij = np.asarray(Rij)
        
        seq_sep_unique, group_idx = np.unique(seq_sep, return_inverse=True)
        Rij_mean = np.array([Rij[group_idx == i].mean() for i in range(len(seq_sep_unique))])
        Rij_sd = np.array([Rij[group_idx == i].std() for i in range(len(seq_sep_unique))])
        
        def scaling_law(seq_sep, nu):
            return 5.5 * seq_sep**nu   #https://pmc.ncbi.nlm.nih.gov/articles/PMC7450210/#R53
        
        popt, pcov = curve_fit(scaling_law, seq_sep, Rij, p0=(0.5), bounds=[0,1])
        nu_fit = popt[0]
        
        x_fit = np.linspace(0, len(sel), 100)
        y_fit = scaling_law(x_fit, nu_fit)
        

        if plotting:
            plt.figure(figsize=(4,2.5))
            plt.errorbar(seq_sep_unique, Rij_mean, yerr=Rij_sd, fmt='o', 
                         markersize=6, mfc='grey', mec='k', ecolor='k', capsize=2, capthick=1)
            plt.plot(x_fit, y_fit, '--', color='k', linewidth=0.5)
            plt.xlabel(r'$|i-j|$')
            plt.ylabel(r'$\langle R_{i,j}^2 \rangle^{1/2}$ [Å]')
            plt.title(f'{sim_names[i_seq]}: V{version}, nu = {nu_fit:.3f}')
            plt.show()
            
        values_v.append(nu_fit)
        
    v_mean[i_seq] = np.mean(values_v)
    v_SD[i_seq] = np.std(values_v)
    v_SEM[i_seq] = np.std(values_v)/len(values_v)**0.5  
    
df_out = pd.DataFrame({
    "sim_name": sim_names,
    "nu_mean": v_mean,
    "nu_sd": v_SD,
    "nu_SEM": v_SEM,
    })

df_out.to_pickle(out_file)
     

