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


path_results = [                                        # ascending order (size), remark: colorbars hardcoded 
                ('./Pep_1_sims/N8/results_pot.pkl', 8),
                ('./Pep_1_sims/N16/results_pot.pkl', 16),
                ('./Pep_1_sims/N32/results_pot.pkl', 32),
                ('./Pep_1_sims/N64/results_pot.pkl', 64),
                ('./Pep_1_sims/N128/results_pot.pkl', 128),
                ('./Pep_1_sims/N256/results_pot.pkl', 256),
                ('./Pep_1_sims/N512/results_pot.pkl', 512),    
                ('./Pep_1_sims/N1024/results_pot.pkl', 1024),    
                ('./Pep_1_sims/N2048/results_pot.pkl', 2048),  
                ('./Pep_1_sims/N4096/results_pot.pkl', 4096),  
                ]


bulk_density = 1.19


path_results_scram = [                                  # ascending order (size)
                ('./Pep_2_sims//N8/results_pot.pkl', 8),
                ('./Pep_2_sims//N16/results_pot.pkl', 16),
                ('./Pep_2_sims//N32/results_pot.pkl', 32),
                ('./Pep_2_sims//N64/results_pot.pkl', 64),
                ('./Pep_2_sims//N128/results_pot.pkl', 128),
                ('./Pep_2_sims//N256/results_pot.pkl', 256),
                ('./Pep_2_sims//N512/results_pot.pkl', 512),
                ('./Pep_2_sims//N1024/results_pot.pkl', 1024),
                ('./Pep_2_sims//N2048/results_pot.pkl', 2048),
                ('./Pep_2_sims//N4096/results_pot.pkl', 4096),
                ]


bulk_density_scram = 1.14


stride_cbar_label = 2


# %% Read results

n_mol = []
all_dat = []
for path in path_results:
    
    with open(path[0], 'rb') as f:
        data = pickle.load(f)
        all_dat.append(data)
        n_mol.append(path[1])
        
n_mol_scram = []
all_dat_scram = []
for path in path_results_scram:

    with open(path[0], 'rb') as f:
        data = pickle.load(f)
        all_dat_scram.append(data)
        n_mol_scram.append(path[1])
  

# %% PE  --- key figure

bound_rel_dens = [0.0, 1.1]
# bound_rel_dens = [0.01, 1.5]

fig,ax = plt.subplots(figsize=(5,3.5))

colormap = plt.cm.inferno
colors = colormap(np.linspace(0.0, 1, len(all_dat)))

for i_dat, dat in enumerate(all_dat):
    
    centers_dens_rel = np.array(dat[2])/bulk_density
    pe_means = np.array(dat[3])
    
    mask_den = (centers_dens_rel > bound_rel_dens[0]) & (centers_dens_rel < bound_rel_dens[1])   
   
    mp = ax.plot(
        # dist_int[mask_den]/10,
        centers_dens_rel[mask_den],
        pe_means[mask_den],
        'o-',                   
        color='black',             
        markerfacecolor=colors[i_dat],     
        markeredgecolor='black',    
        markeredgewidth=0.8,         
        label=n_mol[i_dat]
    )

sm = plt.cm.ScalarMappable(cmap=colormap, norm=LogNorm(vmin=n_mol[0], vmax=n_mol[-1]))
sm.set_array([])  # Needed to make ScalarMappable work for colorbar
cbar_ax = fig.add_axes([0.41, 0.82, 0.49, 0.05])  # Adjust these values to position the colorbar
cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")

n_mol_ticks = n_mol[::stride_cbar_label]
cbar_ax.xaxis.set_major_locator(LogLocator(base=2, subs=(1,), numticks=len(n_mol_ticks)))
cbar_ax.xaxis.set_minor_locator(NullLocator())
cbar.set_ticks(n_mol_ticks)
cbar.set_ticklabels([f"{t:d}" for t in n_mol_ticks], fontsize=11)
cbar.set_label(r'$N_{\text{pep}}$', labelpad=2)

ax.set_xlabel(r'$c$ / $c_{\text{dense}}$')
ax.set_ylabel(r'Electric potential [mV]')
# plt.legend(ncol=2)
ax.set_xlim([0.0, 1.12])
ax.set_xticks(np.linspace(0, 1, 6))
ax.set_ylim([-5, 80])
ax.invert_xaxis()   
plt.tight_layout()
plt.savefig('pe_summ.png', dpi=400, transparent=True)
plt.show()

    
# %% PE  --- key figure (scrambled)

bound_rel_dens = [0.0, 1.1]
# bound_rel_dens = [0.01, 1.5]

fig,ax = plt.subplots(figsize=(5,3.5))

colormap = plt.cm.inferno
colors = colormap(np.linspace(0.0, 1, len(all_dat_scram)))

for i_dat, dat in enumerate(all_dat_scram):
    
    centers_dens_rel = np.array(dat[2])/bulk_density_scram
    pe_means = np.array(dat[3])
    
    mask_den = (centers_dens_rel > bound_rel_dens[0]) & (centers_dens_rel < bound_rel_dens[1])   
   
    mp = ax.plot(
        # dist_int[mask_den]/10,
        centers_dens_rel[mask_den],
        pe_means[mask_den],
        'o-',                   
        color='black',             
        markerfacecolor=colors[i_dat],     
        markeredgecolor='black',    
        markeredgewidth=0.8,         
        label=n_mol[i_dat]
    )

sm = plt.cm.ScalarMappable(cmap=colormap, norm=LogNorm(vmin=n_mol[0], vmax=n_mol[-1]))
sm.set_array([])  # Needed to make ScalarMappable work for colorbar
cbar_ax = fig.add_axes([0.41, 0.82, 0.49, 0.05])  # Adjust these values to position the colorbar
cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")

n_mol_ticks = n_mol_scram[::stride_cbar_label]
cbar_ax.xaxis.set_major_locator(LogLocator(base=2, subs=(1,), numticks=len(n_mol_ticks)))
cbar_ax.xaxis.set_minor_locator(NullLocator())
cbar.set_ticks(n_mol_ticks)
cbar.set_ticklabels([f"{t:d}" for t in n_mol_ticks], fontsize=11)
cbar.set_label(r'$N_{\text{pep}}$', labelpad=2)

ax.set_xlabel(r'$c$ / $c_{\text{dense}}$')
ax.set_ylabel(r'Electric potential [mV]')
# plt.legend(ncol=2)
ax.set_xlim([0.0, 1.12])
ax.set_xticks(np.linspace(0, 1, 6))
ax.set_ylim([-5, 80])
ax.invert_xaxis()   
plt.tight_layout()
plt.savefig('pe_summ_scram.png', dpi=400, transparent=True)
plt.show()



