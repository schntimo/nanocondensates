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
                ('./Pep_1_sims/N8/results_v2.pkl', 8),
                ('./Pep_1_sims/N16/results_v2.pkl', 16),
                ('./Pep_1_sims/N32/results_v2.pkl', 32),
                ('./Pep_1_sims/N64/results_v2.pkl', 64),
                ('./Pep_1_sims/N128/results_v2.pkl', 128),
                ('./Pep_1_sims/N256/results_v2.pkl', 256),
                ('./Pep_1_sims/N512/results_v2.pkl', 512),    
                ('./Pep_1_sims/N1024/results_v2.pkl', 1024),    
                ('./Pep_1_sims/N2048/results_v2.pkl', 2048),  
                ('./Pep_1_sims/N4096/results_v2.pkl', 4096),  
                ]


bulk_density = 1.19


path_results_scram = [                                        # ascending order (size)
                ('./Pep_2_sims/N8/results_v2.pkl', 8),
                ('./Pep_2_sims/N16/results_v2.pkl', 16),
                ('./Pep_2_sims/N32/results_v2.pkl', 32),
                ('./Pep_2_sims/N64/results_v2.pkl', 64),
                ('./Pep_2_sims/N128/results_v2.pkl', 128),
                ('./Pep_2_sims/N256/results_v2.pkl', 256),
                ('./Pep_2_sims/N512/results_v2.pkl', 512),
                ('./Pep_2_sims/N1024/results_v2.pkl', 1024),
                ('./Pep_2_sims/N2048/results_v2.pkl', 2048),
                ('./Pep_2_sims/N4096/results_v2.pkl', 4096),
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
  

# %% Publication density plots

# Inputs
COM_reference_window = [20, 60]     # Angstroms
dens_tresh_int = [0.98, 0.02]
idx_used = np.where(np.array(n_mol) == 1024)[0][0]


dat = all_dat[idx_used]

diam = np.array(dat[0])/10      # nm
centers = np.array(dat[2])
dens_R = np.array(dat[3])
dens_D = np.array(dat[5])
dens_W = np.array(dat[7])
dens_tot = np.array(dat[9]) 

plt.figure(figsize=(6,4))
plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.ylabel('Density [g/mL]')
plt.xlabel('COM distance [nm]')
plt.title('Total density')
plt.legend(frameon=False)
plt.show()


# get reference densities & define interfacial region 
mask_ref = (centers > COM_reference_window[0]) & (centers < COM_reference_window[1])
dens_R_ref = np.mean(dens_R[mask_ref])
dens_D_ref = np.mean(dens_D[mask_ref])
dens_W_ref = np.mean(dens_W[mask_ref])
dens_tot_ref = np.mean(dens_tot[mask_ref])

mask_interface = (dens_tot/dens_tot_ref < dens_tresh_int[0]) & (dens_tot/dens_tot_ref > dens_tresh_int[1]) & (centers > COM_reference_window[0])
lower_b_int = centers[mask_interface][0]
upper_b_int = centers[mask_interface][-1]

plt.figure(figsize=(4,3))
plt.plot(centers/10, dens_R/dens_R_ref, '-', color='b', label='R')
plt.plot(centers/10, dens_D/dens_D_ref, '-', color='r', label='D')
plt.plot(centers/10, dens_W/dens_W_ref, '-', color='g', label='W')
# plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.ylabel(r'$c$ / $c_{\text{dense}}$')
plt.xlabel('COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.legend(frameon=False, loc='upper right')
plt.axvspan(lower_b_int/10, upper_b_int/10, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.xlim([3, 19])
plt.ylim([-0.1, 1.2])
plt.tight_layout()
plt.savefig('density_profile.png', dpi=300, transparent=True)
plt.show()


# Scrambled
COM_reference_window = [20, 60]     # Angstroms
dens_tresh_int = [0.98, 0.02]
idx_used = np.where(np.array(n_mol_scram) == 1024)[0][0]


dat = all_dat_scram[idx_used]

diam = np.array(dat[0])/10      # nm
centers = np.array(dat[2])
dens_R = np.array(dat[3])
dens_D = np.array(dat[5])
dens_W = np.array(dat[7])
dens_tot = np.array(dat[9]) 

plt.figure(figsize=(6,4))
plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.ylabel('Density [g/mL]')
plt.xlabel('COM distance [nm]')
plt.title('Total density')
plt.legend(frameon=False, loc='lower left')
plt.show()


# get reference densities & define interfacial region 
mask_ref = (centers > COM_reference_window[0]) & (centers < COM_reference_window[1])
dens_R_ref = np.mean(dens_R[mask_ref])
dens_D_ref = np.mean(dens_D[mask_ref])
dens_W_ref = np.mean(dens_W[mask_ref])
dens_tot_ref = np.mean(dens_tot[mask_ref])

mask_interface = (dens_tot/dens_tot_ref < dens_tresh_int[0]) & (dens_tot/dens_tot_ref > dens_tresh_int[1]) & (centers > COM_reference_window[0])
lower_b_int = centers[mask_interface][0]
upper_b_int = centers[mask_interface][-1]

plt.figure(figsize=(4,3))
plt.plot(centers/10, dens_R/dens_R_ref, '-', color='b', label='R')
plt.plot(centers/10, dens_D/dens_D_ref, '-', color='r', label='D')
plt.plot(centers/10, dens_W/dens_W_ref, '-', color='g', label='W')
# plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.ylabel(r'$c$ / $c_{\text{dense}}$')
plt.xlabel('COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
# plt.legend(frameon=False, loc='lower left')
plt.legend(frameon=False, loc='upper right')
plt.axvspan(lower_b_int/10, upper_b_int/10, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.xlim([3, 19])
plt.ylim([-0.1, 1.2])
plt.tight_layout()
plt.savefig('density_profile_scram.png', dpi=300, transparent=True)
plt.show()


# %% All density profiles

matplotlib.rcParams['font.size'] = 11  # Adjust the size as needed

fig,ax = plt.subplots(figsize=(12,6), ncols=5, nrows=2)
fig.subplots_adjust(wspace=0.35, hspace=0.3) 

dens_tresh_int = [0.98, 0.02]

y_lim = [-0.1, 1.4]
y_ticks = [0, 0.3, 0.6, 0.9, 1.2]

limits_dens_plot = [
                    (0.5, 4),
                    (0.5, 5),
                    (0.5, 6),
                    (0.5, 8),
                    (0.5, 9),
                    (0.5, 12),
                    (0.5, 14),
                    (0.5, 19),
                    (0.5, 24),
                    (0.5, 29),
                    ]

ref_windows = [
                    (0.5, 1),
                    (0.5, 1),
                    (0.5, 2),
                    (0.5, 2),
                    (0.1, 2),
                    (0.5, 3),
                    (0.5, 4),
                    (0.5, 6),
                    (0.5, 9),
                    (0.5, 11),
                    ]

colormap = plt.cm.inferno
colors = colormap(np.linspace(0.0, 1, len(all_dat)))

for i_dat, dat in enumerate(all_dat):
    
    n_pep = path_results[i_dat][1]
      
    centers = np.array(dat[2])/10
    dens_R = np.array(dat[3])
    dens_D = np.array(dat[5])
    dens_W = np.array(dat[7])
    dens_tot = np.array(dat[9]) 
    
    # get reference densities & define interfacial region 
    mask_ref = (centers > ref_windows[i_dat][0]) & (centers < ref_windows[i_dat][1])
    dens_tot_ref = np.mean(dens_tot[mask_ref])
    
    mask_interface = (dens_tot/dens_tot_ref < dens_tresh_int[0]) & (dens_tot/dens_tot_ref > dens_tresh_int[1]) & (centers > ref_windows[i_dat][0])
    lower_b_int = centers[mask_interface][0]
    upper_b_int = centers[mask_interface][-1]
    
    ax.flat[i_dat].plot(centers, dens_tot, '-', color='k', label='Total')
    ax.flat[i_dat].plot(centers, dens_R, '-', color='b', label='R')
    ax.flat[i_dat].plot(centers, dens_D, '-', color='r', label='D')
    ax.flat[i_dat].plot(centers, dens_W, '-', color='g', label='W')
    ax.flat[0].legend(frameon=False, bbox_to_anchor=(6.5, 1.35), ncol=4)
    ax.flat[i_dat].axvspan(lower_b_int, upper_b_int, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
    ax.flat[i_dat].set_xlim(limits_dens_plot[i_dat])
    ax.flat[i_dat].set_ylim(y_lim)
    ax.flat[i_dat].set_yticks(y_ticks)
    ax.flat[i_dat].set_title(r'N$_{\text{pep}}$ = ' + f'{n_pep}', fontsize=11)
    
    if (i_dat != 0) & (i_dat != 5):
        ax.flat[i_dat].set_yticklabels([])
    else:
        ax.flat[i_dat].set_ylabel(r'$c$ [g/mL]')
    
    if i_dat > 4:
        ax.flat[i_dat].set_xlabel(r'$r_{\text{COM}}$ [nm]')
        
plt.tight_layout()
plt.savefig('all_dens.png', dpi = 400, transparent=True)
plt.show()
        

# %% All density profiles -scram

matplotlib.rcParams['font.size'] = 11  # Adjust the size as needed

fig,ax = plt.subplots(figsize=(12,6), ncols=5, nrows=2)
fig.subplots_adjust(wspace=0.35, hspace=0.3) 

dens_tresh_int = [0.98, 0.02]

y_lim = [-0.1, 1.4]
y_ticks = [0, 0.3, 0.6, 0.9, 1.2]

limits_dens_plot = [
                    (0.5, 4),
                    (0.5, 5),
                    (0.5, 6),
                    (0.5, 8),
                    (0.5, 9),
                    (0.5, 12),
                    (0.5, 14),
                    (0.5, 19),
                    (0.5, 24),
                    (0.5, 29),
                    ]

ref_windows = [
                    (0.5, 1),
                    (0.5, 1),
                    (0.5, 2),
                    (0.5, 2),
                    (0.1, 2),
                    (0.5, 3),
                    (0.5, 4),
                    (0.5, 6),
                    (0.5, 9),
                    (0.5, 11),
                    ]

colormap = plt.cm.inferno
colors = colormap(np.linspace(0.0, 1, len(all_dat_scram)))

for i_dat, dat in enumerate(all_dat_scram):
    
    n_pep = path_results[i_dat][1]
      
    centers = np.array(dat[2])/10
    dens_R = np.array(dat[3])
    dens_D = np.array(dat[5])
    dens_W = np.array(dat[7])
    dens_tot = np.array(dat[9]) 
    
    # get reference densities & define interfacial region 
    mask_ref = (centers > ref_windows[i_dat][0]) & (centers < ref_windows[i_dat][1])
    dens_tot_ref = np.mean(dens_tot[mask_ref])
    
    mask_interface = (dens_tot/dens_tot_ref < dens_tresh_int[0]) & (dens_tot/dens_tot_ref > dens_tresh_int[1]) & (centers > ref_windows[i_dat][0])
    lower_b_int = centers[mask_interface][0]
    upper_b_int = centers[mask_interface][-1]
    
    ax.flat[i_dat].plot(centers, dens_tot, '-', color='k', label='Total')
    ax.flat[i_dat].plot(centers, dens_R, '-', color='b', label='R')
    ax.flat[i_dat].plot(centers, dens_D, '-', color='r', label='D')
    ax.flat[i_dat].plot(centers, dens_W, '-', color='g', label='W')
    ax.flat[0].legend(frameon=False, bbox_to_anchor=(6.5, 1.35), ncol=4)
    ax.flat[i_dat].axvspan(lower_b_int, upper_b_int, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
    ax.flat[i_dat].set_xlim(limits_dens_plot[i_dat])
    ax.flat[i_dat].set_ylim(y_lim)
    ax.flat[i_dat].set_yticks(y_ticks)
    ax.flat[i_dat].set_title(r'N$_{\text{pep}}$ = ' + f'{n_pep}', fontsize=11)
    
    if (i_dat != 0) & (i_dat != 5):
        ax.flat[i_dat].set_yticklabels([])
    else:
        ax.flat[i_dat].set_ylabel(r'$c$ [g/mL]')
    
    if i_dat > 4:
        ax.flat[i_dat].set_xlabel(r'$r_{\text{COM}}$ [nm]')
        
plt.tight_layout()
plt.savefig('all_dens_scram.png', dpi = 400, transparent=True)
plt.show()
        
        
    
        
    



    


