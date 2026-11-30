import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib
from scipy.integrate import trapezoid
import os


# %% Inputs

out_name = 'all_barr_pep1.png'

all_path_sims = [
                './Pep_1/N1',
                './Pep_1/N4',
                './Pep_1/N16',
                './Pep_1/N64',
                './Pep_1/N128',
                './Pep_1/N256',
                './Pep_1/N512',
                ]

all_Npep = [
        1,
        4,
        16,
        64,
        128,
        256,
        512,   
        ]


all_range_tested = [                # Angstroms (actually only impacts plotting x range)
                    [10, 100],
                    [10, 100],
                    [20, 150],
                    [50, 200],
                    [80, 250],
                    [100, 300],
                    [150, 350],
                    ]

ylim = [-1, 5]


# %% Other definitions

bin_width = 5    # use 5 A as standard width

kT = 0.5922

prefix_sim_folders = 'seed_'
filename_pmf = 'output_pull.dat'

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Verdana']
matplotlib.rcParams['font.size'] = 12  # Adjust the size as needed


# %% Main loop

fig,ax = plt.subplots(figsize=(12,6), ncols=4, nrows=2)
fig.delaxes(ax.flat[-1])


for i_sim, path_sims in enumerate(all_path_sims):
    range_tested = all_range_tested[i_sim]
    Npep = all_Npep[i_sim]
    
    def find_subfolders_with_prefix(root_dir, prefix):
        matching_subfolders = []
        for root, dirs, files in os.walk(root_dir):
            for dir_name in dirs:
                if dir_name.startswith(prefix):
                    matching_subfolders.append(os.path.join(root, dir_name))
        
        return matching_subfolders
    
    folders = find_subfolders_with_prefix(path_sims, prefix_sim_folders)
    N_sims = len(folders)
    
    all_data = [np.loadtxt(folder + '\\' + filename_pmf) for folder in folders]
    lambda_values = [data[:, -3] for data in all_data]
    pmf_values = [data[:, -1] for data in all_data]
    
    lambda_flattened = np.array([item for sublist in lambda_values for item in sublist])
    pmf_flattened = np.array([item for sublist in pmf_values for item in sublist])
    
    bins_lambda = np.linspace(range_tested[0], range_tested[1], int(np.abs(range_tested[0]-range_tested[1])/bin_width)+1)
    
    bin_centers = []
    all_val_bins = []
    exp_avg_bins = []
    exp_avg_SE = []
    SOavg_bins = []
    SOavg_SE = []
    
    for i_bin, x_low in enumerate(bins_lambda[:-1]):
        mask = (lambda_flattened >= bins_lambda[i_bin]) & (lambda_flattened < bins_lambda[i_bin+1])
        bin_centers.append(np.mean(bins_lambda[i_bin:i_bin+2]))
        
        values_unflitered = pmf_flattened[mask]
        
        values_std = np.std(values_unflitered)
        values = values_unflitered[np.abs(values_unflitered - np.mean(values_unflitered))/values_std < 5]
        
        
        
        values_exp = np.exp(-values/kT)
        exp_avg_value = -kT*np.log(np.mean(values_exp))
        
        M = N_sims
        SO_avg_value = np.mean(values) - 1/(2*kT)*M/(M-1)*(np.mean(values**2) - np.mean(values)**2)
        
        all_val_bins.append(values)
        exp_avg_bins.append(exp_avg_value)
        SOavg_bins.append(SO_avg_value)
        
        # compute std
        SE_exp = np.sqrt((-kT/np.mean(values_exp))**2*np.std(values_exp)**2) / N_sims**0.5
        SE_2nd = np.sqrt((1+1/kT*(M/(M-1))*np.mean(values))**2*np.std(values)**2 + (1/(2*kT)*(M/(M-1)))**2 * np.std(values**2)**2) / N_sims**0.5
        
        exp_avg_SE.append(SE_exp)
        SOavg_SE.append(SE_2nd)
        
    

    for idx, dat_lam in enumerate(lambda_values):
        dat_pmf = pmf_values[idx]
        ax.flat[i_sim].plot(dat_lam/10, dat_pmf, alpha = 0.4)
    ax.flat[i_sim].errorbar(np.array(bin_centers)/10, SOavg_bins, yerr=SOavg_SE, color='b', linewidth=3, marker='o', ecolor='b',
                 label='PMF', markerfacecolor= 'white',
                  elinewidth = 1.4, capsize=2, markersize=6, markeredgewidth=2)
    ax.flat[i_sim].hlines(0, -100, 100, linestyles='--', color='k', linewidth=1)
    ax.flat[i_sim].set_ylim([ylim[0], ylim[1]])
    ax.flat[i_sim].set_xlim([range_tested[0]/10, range_tested[1]/10])
    ax.flat[i_sim].set_title(r'$N_{\text{pep}}$ =' + f' {Npep}', fontsize=12)
    
    if (i_sim != 0) & (i_sim != 4):
        ax.flat[i_sim].set_yticklabels([])
    else:
        ax.flat[i_sim].set_ylabel(r'$W$ [kcal/mol]')
    
    if i_sim > 2:
        ax.flat[i_sim].set_xlabel(r'COM distance [nm]')
    
    if i_sim > -1:
        ax.flat[i_sim].legend(frameon=False)


plt.tight_layout(pad=0.5, w_pad=1.5, h_pad=1.5)
plt.savefig(out_name, dpi = 400, transparent=True)
plt.show()
        
    
    









