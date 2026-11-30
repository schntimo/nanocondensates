"""

Summary interfacial structuring analysis

"""


import numpy as np
import matplotlib 
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogLocator, FormatStrFormatter, NullLocator
import matplotlib.colors as mcolors


import pickle

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Verdana']
matplotlib.rcParams['font.size'] = 12  # Adjust the size as needed


# %% Inputs

path_results_wt_all = [                                        # ascending order (size)
                (('./WT/Interfacial_struct/v1/N4/results_FUS_v2.pkl', './WT/Interfacial_struct/v2/N4/results_FUS_v2.pkl', './WT/Interfacial_struct/v3/N4/results_FUS_v2.pkl'), 4),
                (('./WT/Interfacial_struct/v1/N16/results_FUS_v2.pkl', './WT/Interfacial_struct/v2//N16/results_FUS_v2.pkl', './WT/Interfacial_struct/v3/N16/results_FUS_v2.pkl'), 16),
                (('./WT/Interfacial_struct/v1/N64/results_FUS_v2.pkl', './WT/Interfacial_struct/v2//N64/results_FUS_v2.pkl', './WT/Interfacial_struct/v3/N64/results_FUS_v2.pkl'), 64),
                (('./WT/Interfacial_struct/v1/N256/results_FUS_v2.pkl', './WT/Interfacial_struct/v2/N256/results_FUS_v2.pkl', './WT/Interfacial_struct/v3/N256/results_FUS_v2.pkl'), 256),
                ]


bulk_density_wt = 0.5413


path_results_mut_all = [                                        # ascending order (size)
                (('./Mut/Interfacial_struct/v1/N4/results_FUS_v2.pkl', './Mut/Interfacial_struct/v2/N4/results_FUS_v2.pkl', './Mut/Interfacial_struct/v3/N4/results_FUS_v2.pkl'), 4),
                (('./Mut/Interfacial_struct/v1/N16/results_FUS_v2.pkl', './Mut/Interfacial_struct/v2//N16/results_FUS_v2.pkl', './Mut/Interfacial_struct/v3/N16/results_FUS_v2.pkl'), 16),
                (('./Mut/Interfacial_struct/v1/N64/results_FUS_v2.pkl', './Mut/Interfacial_struct/v2//N64/results_FUS_v2.pkl', './Mut/Interfacial_struct/v3/N64/results_FUS_v2.pkl'), 64),
                (('./Mut/Interfacial_struct/v1/N256/results_FUS_v2.pkl', './Mut/Interfacial_struct/v2/N256/results_FUS_v2.pkl', './Mut/Interfacial_struct/v3/N256/results_FUS_v2.pkl'), 256),
                ]

bulk_density_mut = 0.5087

stride_cbar_label = 1

bound_rel_dens = [0.25, 1.2]
xlim = [0.2, 1.2]
ylim = [0.15, 0.65]


# %% Read results

n_mol_wt = []
all_dat_wt = []
for paths in path_results_wt_all:
    dat_repl = []
    n_mol_wt.append(paths[1])
    for path in paths[0]:
        with open(path, 'rb') as f:
            data = pickle.load(f)
            dat_repl.append(data)
    all_dat_wt.append(dat_repl)

    
n_mol_mut = []
all_dat_mut = []
for paths in path_results_mut_all:
    dat_repl = []
    n_mol_mut.append(paths[1])
    for path in paths[0]:
        with open(path, 'rb') as f:
            data = pickle.load(f)
            dat_repl.append(data)
    all_dat_mut.append(dat_repl)
  

# %% Orientation analysis - based on COM of both LCDs


fig,ax = plt.subplots(figsize=(6,4), ncols=2, nrows=2)

colormap = plt.cm.inferno
colors = colormap(np.linspace(0.0, 1, len(all_dat_wt)))

for i_dat, (dat_wt, dat_mut) in enumerate(zip(all_dat_wt, all_dat_mut)):
    
    all_centers_dens_rel_wt = []
    all_centers_dens_rel_mut = []
    all_cos2_means_wt = []
    all_cos2_means_mut = []
    
    for idx_rep, (dat_rep_wt, dat_rep_mut) in enumerate(zip(dat_wt, dat_mut)):

        centers_dens_rel_wt = np.array(dat_rep_wt[27])/bulk_density_wt
        centers_dens_rel_mut = np.array(dat_rep_mut[27])/bulk_density_mut
    
        cos2_means_wt = np.array(dat_rep_wt[28])
        cos2_means_mut = np.array(dat_rep_mut[28])
        
        mask_den_wt = (centers_dens_rel_wt > bound_rel_dens[0]) & (centers_dens_rel_wt < bound_rel_dens[1])   
        mask_den_mut = (centers_dens_rel_mut > bound_rel_dens[0]) & (centers_dens_rel_mut < bound_rel_dens[1])   
        
        all_centers_dens_rel_wt.append(centers_dens_rel_wt[mask_den_wt])
        all_centers_dens_rel_mut.append(centers_dens_rel_mut[mask_den_mut])
        
        all_cos2_means_wt.append(cos2_means_wt[mask_den_wt])
        all_cos2_means_mut.append(cos2_means_mut[mask_den_mut])
        
    centers_dens_rel_wt_mean = np.mean(all_centers_dens_rel_wt, axis=0)
    centers_dens_rel_wt_std = np.std(all_centers_dens_rel_wt, axis=0)
    cos2_means_wt_mean = np.mean(all_cos2_means_wt, axis=0)
    cos2_means_wt_std = np.std(all_cos2_means_wt, axis=0)
    
    centers_dens_rel_mut_mean = np.mean(all_centers_dens_rel_mut, axis=0)
    centers_dens_rel_mut_std = np.std(all_centers_dens_rel_mut, axis=0)
    cos2_means_mut_mean = np.mean(all_cos2_means_mut, axis=0)
    cos2_means_mut_std = np.std(all_cos2_means_mut, axis=0)
    
    if np.max(centers_dens_rel_wt_std) + np.max(centers_dens_rel_mut_std) > 1e-6:
        raise ValueError('Density bins dont match')
    
    ax.flat[i_dat].errorbar(
        centers_dens_rel_wt_mean,
        cos2_means_wt_mean,
        yerr=cos2_means_wt_std,  
        fmt='o-',
        color='black',
        markerfacecolor=colors[i_dat],
        markeredgecolor='black',
        markeredgewidth=0.8,
        capsize=3,
        label='WT'
    )
    
    ax.flat[i_dat].errorbar(
        centers_dens_rel_mut_mean,
        cos2_means_mut_mean,
        yerr=cos2_means_mut_std,  
        fmt='s--',                   
        color='black',
        markerfacecolor=colors[i_dat],
        markeredgecolor='black',
        markeredgewidth=0.8,
        capsize=3,
        label='Mut',
    )

    
    if i_dat < 2:
        ax.flat[i_dat].set_xticklabels([])
    else:
        ax.flat[i_dat].set_xlabel(r'$c$ / $c_{\text{dense}}$')
    if i_dat%2 == 1:
        ax.flat[i_dat].set_ylabel('')
    else:
        ax.flat[i_dat].set_ylabel(r'cos$^2$($\theta$)')

    # plt.legend(ncol=2)
    ax.flat[i_dat].set_xlim([xlim[0], xlim[1]])
    ax.flat[i_dat].set_xticks(np.linspace(0.4, 1, 4))
    ax.flat[i_dat].set_ylim(ylim)
    ax.flat[i_dat].invert_xaxis()   
    ax.flat[i_dat].legend(frameon=False, loc='upper left', ncol=2, fontsize=11.5)
    # ax.flat[i_dat].text(1.17, 0.5, r'$N_{\text{pep}}$ =' + f' {n_mol_wt[i_dat]}') 
    ax.flat[i_dat].set_title(r'$N_{\text{prot}}$ =' + f' {n_mol_wt[i_dat]}', fontsize=11.5) 
    
ax.flat[-1].set_xlabel(r'$c$ / $c_{\text{dense}}$')

plt.tight_layout(pad=0.6, w_pad=1.4, h_pad=1.9)
plt.savefig('orient_FUS_com_LCD.png', dpi=400, transparent=True)
plt.show()


        

