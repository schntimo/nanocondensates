"""

Summary interfacial structuring analysis

"""


import numpy as np
import matplotlib 
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogLocator, FormatStrFormatter, NullLocator
import matplotlib.colors as mcolors
import copy


import pickle

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Verdana']
matplotlib.rcParams['font.size'] = 12  # Adjust the size as needed


# %% Inputs

path_replicates_block= [                                        
                'Pep_1_sims/N1024/results.pkl',
                'Pep_1_sims/N1024_v2/results.pkl',
                'Pep_1_sims/N1024_v3/results.pkl',
                ]


path_replicates_scram = [                                        
                'Pep_2_sims/N1024/results.pkl',
                'Pep_2_sims/N1024_v2/results.pkl',
                'Pep_2_sims/N1024_v3/results.pkl',
                ]


figsize=(4,3)

# %% Read results

all_dat_block = []
for path in path_replicates_block:
    with open(path, 'rb') as f:
        data = pickle.load(f)
        all_dat_block.append(data)
        
        
all_dat_scram = []
for path in path_replicates_scram:

    with open(path, 'rb') as f:
        data = pickle.load(f)
        all_dat_scram.append(data)


# %% Publication density plots - block

dat_all = copy.copy(all_dat_block)

# Inputs
COM_reference_window = [20, 60]     # Angstroms
dens_tresh_int = [0.98, 0.02]

min_len = np.min([len(value[2]) for value in dat_all])

diams = []
centers = []
dens_Rs = []
dens_Ds = []
dens_Ws = []
dens_tots = []
mf_Rs = []
mf_Ds = []
mf_Ws = []
for dat in dat_all: 
    diams.append(np.array(dat[0])/10)      # nm
    centers.append(np.array(dat[2])[:min_len])
    dens_Rs.append(np.array(dat[3])[:min_len])
    dens_Ds.append(np.array(dat[5])[:min_len])
    dens_Ws.append(np.array(dat[7])[:min_len])
    dens_tots.append(np.array(dat[9])[:min_len])
    mf_Rs.append(np.array(dat[15])[:min_len])
    mf_Ds.append(np.array(dat[16])[:min_len])
    mf_Ws.append(np.array(dat[17])[:min_len])
          
diams_mean = np.mean(diams)
diams_std = np.mean(diams)
centers_mean = np.mean(centers, axis=0)
centers_std = np.std(centers, axis=0)
dens_Rs_mean = np.mean(dens_Rs, axis=0)
dens_Rs_std = np.std(dens_Rs, axis=0)
dens_Ds_mean = np.mean(dens_Ds, axis=0)
dens_Ds_std = np.std(dens_Ds, axis=0)
dens_Ws_mean = np.mean(dens_Ws, axis=0)
dens_Ws_std = np.std(dens_Ws, axis=0)
dens_tots_mean = np.mean(dens_tots, axis=0)
dens_tots_std = np.std(dens_tots, axis=0)
dens_tots_mean = np.mean(dens_tots, axis=0)
dens_tots_std = np.std(dens_tots, axis=0)
mf_Rs_mean = np.mean(mf_Rs, axis=0)
mf_Rs_std = np.std(mf_Rs, axis=0)
mf_Ds_mean = np.mean(mf_Ds, axis=0)
mf_Ds_std = np.std(mf_Ds, axis=0)
mf_Ws_mean = np.mean(mf_Ws, axis=0)
mf_Ws_std = np.std(mf_Ws, axis=0)


if np.max(centers_std) > 0:
    raise ValueError('bin centers dont match')
    
centers = centers_mean

plt.figure(figsize=(6,4))
plt.plot(centers/10, dens_tots_mean, '-', color='k', label='Total')
plt.fill_between(centers/10, dens_tots_mean - dens_tots_std, dens_tots_mean + dens_tots_std, color='k', alpha=0.2, linewidth=0, label='Error')
plt.ylabel('Density [g/mL]')
plt.xlabel('COM distance [nm]')
plt.title('Total density')
# plt.ylim([1.15, 1.25])
plt.legend(frameon=False)
plt.show()

# get reference densities & define interfacial region 
mask_ref = (centers > COM_reference_window[0]) & (centers < COM_reference_window[1])
dens_R_ref = np.mean(dens_Rs_mean[mask_ref])
dens_D_ref = np.mean(dens_Ds_mean[mask_ref])
dens_W_ref = np.mean(dens_Ws_mean[mask_ref])
dens_tot_ref = np.mean(dens_tots_mean[mask_ref])

mask_interface = (dens_tots_mean/dens_tot_ref < dens_tresh_int[0]) & (dens_tots_mean/dens_tot_ref > dens_tresh_int[1]) & (centers > COM_reference_window[0])
lower_b_int = centers[mask_interface][0]
upper_b_int = centers[mask_interface][-1]

# plot density
plt.figure(figsize=figsize)
plt.plot(centers/10, dens_Rs_mean/dens_R_ref, '-', color='b', label='R')
plt.fill_between(centers/10, dens_Rs_mean/dens_R_ref - dens_Rs_std/dens_R_ref, dens_Rs_mean/dens_R_ref + dens_Rs_std/dens_R_ref, color='b', alpha=0.2, linewidth=0)

plt.plot(centers/10, dens_Ds_mean/dens_D_ref, '-', color='r', label='D')
plt.fill_between(centers/10, dens_Ds_mean/dens_D_ref - dens_Ds_std/dens_D_ref, dens_Ds_mean/dens_D_ref + dens_Ds_std/dens_D_ref, color='r', alpha=0.2, linewidth=0)

plt.plot(centers/10, dens_Ws_mean/dens_W_ref, '-', color='g', label='W')
plt.fill_between(centers/10, dens_Ws_mean/dens_W_ref - dens_Ws_std/dens_W_ref, dens_Ws_mean/dens_W_ref + dens_Ws_std/dens_W_ref, color='g', alpha=0.2, linewidth=0)

# plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.ylabel(r'$c$ / $c_{\text{dense}}$')
plt.xlabel('COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.legend(frameon=False, loc='upper right')
plt.axvspan(lower_b_int/10, upper_b_int/10, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.xlim([0, 19])
plt.ylim([-0.1, 1.2])
# plt.ylim([0.99, 1.01])
plt.tight_layout()
plt.savefig('density_profile_err_block.png', dpi=300, transparent=True)
plt.show()

# plot mass fraction
plt.figure(figsize=figsize)
plt.plot(centers/10, mf_Rs_mean, '-', color='b', label='R')
plt.fill_between(centers/10, mf_Rs_mean - mf_Rs_std, mf_Rs_mean + mf_Rs_std, color='b', alpha=0.2, linewidth=0)

plt.plot(centers/10, mf_Ds_mean, '-', color='r', label='D')
plt.fill_between(centers/10, mf_Ds_mean - mf_Ds_std, mf_Ds_mean + mf_Ds_std, color='r', alpha=0.2, linewidth=0)

plt.plot(centers/10, mf_Ws_mean, '-', color='g', label='W')
plt.fill_between(centers/10, mf_Ws_mean - mf_Ws_std, mf_Ws_mean + mf_Ws_std, color='g', alpha=0.2, linewidth=0)

# plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.ylabel('Mass fraction [-]')
plt.xlabel('COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.legend(frameon=False, loc='upper left')
plt.axvspan(lower_b_int/10, upper_b_int/10, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.xlim([0, 19])
plt.ylim([-0.1, 1.2])
# plt.ylim([0.99, 1.01])
plt.tight_layout()
plt.savefig('mass_frac_profile_err_block.png', dpi=300, transparent=True)
plt.show()



# %% Publication density plots - scram


dat_all = copy.copy(all_dat_scram)

# Inputs
COM_reference_window = [20, 60]     # Angstroms
dens_tresh_int = [0.98, 0.02]

min_len = np.min([len(value[2]) for value in dat_all])

diams = []
centers = []
dens_Rs = []
dens_Ds = []
dens_Ws = []
dens_tots = []
mf_Rs = []
mf_Ds = []
mf_Ws = []
for dat in dat_all: 
    diams.append(np.array(dat[0])/10)      # nm
    centers.append(np.array(dat[2])[:min_len])
    dens_Rs.append(np.array(dat[3])[:min_len])
    dens_Ds.append(np.array(dat[5])[:min_len])
    dens_Ws.append(np.array(dat[7])[:min_len])
    dens_tots.append(np.array(dat[9])[:min_len])
    mf_Rs.append(np.array(dat[15])[:min_len])
    mf_Ds.append(np.array(dat[16])[:min_len])
    mf_Ws.append(np.array(dat[17])[:min_len])
          
diams_mean = np.mean(diams)
diams_std = np.mean(diams)
centers_mean = np.mean(centers, axis=0)
centers_std = np.std(centers, axis=0)
dens_Rs_mean = np.mean(dens_Rs, axis=0)
dens_Rs_std = np.std(dens_Rs, axis=0)
dens_Ds_mean = np.mean(dens_Ds, axis=0)
dens_Ds_std = np.std(dens_Ds, axis=0)
dens_Ws_mean = np.mean(dens_Ws, axis=0)
dens_Ws_std = np.std(dens_Ws, axis=0)
dens_tots_mean = np.mean(dens_tots, axis=0)
dens_tots_std = np.std(dens_tots, axis=0)
dens_tots_mean = np.mean(dens_tots, axis=0)
dens_tots_std = np.std(dens_tots, axis=0)
mf_Rs_mean = np.mean(mf_Rs, axis=0)
mf_Rs_std = np.std(mf_Rs, axis=0)
mf_Ds_mean = np.mean(mf_Ds, axis=0)
mf_Ds_std = np.std(mf_Ds, axis=0)
mf_Ws_mean = np.mean(mf_Ws, axis=0)
mf_Ws_std = np.std(mf_Ws, axis=0)


if np.max(centers_std) > 0:
    raise ValueError('bin centers dont match')
    
centers = centers_mean

plt.figure(figsize=(6,4))
plt.plot(centers/10, dens_tots_mean, '-', color='k', label='Total')
plt.fill_between(centers/10, dens_tots_mean - dens_tots_std, dens_tots_mean + dens_tots_std, color='k', alpha=0.2, linewidth=0, label='Error')
plt.ylabel('Density [g/mL]')
plt.xlabel('COM distance [nm]')
plt.title('Total density')
# plt.ylim([1.15, 1.25])
plt.legend(frameon=False)
plt.show()

# get reference densities & define interfacial region 
mask_ref = (centers > COM_reference_window[0]) & (centers < COM_reference_window[1])
dens_R_ref = np.mean(dens_Rs_mean[mask_ref])
dens_D_ref = np.mean(dens_Ds_mean[mask_ref])
dens_W_ref = np.mean(dens_Ws_mean[mask_ref])
dens_tot_ref = np.mean(dens_tots_mean[mask_ref])

mask_interface = (dens_tots_mean/dens_tot_ref < dens_tresh_int[0]) & (dens_tots_mean/dens_tot_ref > dens_tresh_int[1]) & (centers > COM_reference_window[0])
lower_b_int = centers[mask_interface][0]
upper_b_int = centers[mask_interface][-1]

# plot density
plt.figure(figsize=figsize)
plt.plot(centers/10, dens_Rs_mean/dens_R_ref, '-', color='b', label='R')
plt.fill_between(centers/10, dens_Rs_mean/dens_R_ref - dens_Rs_std/dens_R_ref, dens_Rs_mean/dens_R_ref + dens_Rs_std/dens_R_ref, color='b', alpha=0.2, linewidth=0)

plt.plot(centers/10, dens_Ds_mean/dens_D_ref, '-', color='r', label='D')
plt.fill_between(centers/10, dens_Ds_mean/dens_D_ref - dens_Ds_std/dens_D_ref, dens_Ds_mean/dens_D_ref + dens_Ds_std/dens_D_ref, color='r', alpha=0.2, linewidth=0)

plt.plot(centers/10, dens_Ws_mean/dens_W_ref, '-', color='g', label='W')
plt.fill_between(centers/10, dens_Ws_mean/dens_W_ref - dens_Ws_std/dens_W_ref, dens_Ws_mean/dens_W_ref + dens_Ws_std/dens_W_ref, color='g', alpha=0.2, linewidth=0)

# plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.ylabel(r'$c$ / $c_{\text{dense}}$')
plt.xlabel('COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.legend(frameon=False, loc='upper right')
plt.axvspan(lower_b_int/10, upper_b_int/10, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.xlim([0, 19])
plt.ylim([-0.1, 1.2])
# plt.ylim([0.99, 1.01])
plt.tight_layout()
plt.savefig('density_profile_err_scram.png', dpi=300, transparent=True)
plt.show()

# plot mass fraction
plt.figure(figsize=figsize)
plt.plot(centers/10, mf_Rs_mean, '-', color='b', label='R')
plt.fill_between(centers/10, mf_Rs_mean - mf_Rs_std, mf_Rs_mean + mf_Rs_std, color='b', alpha=0.2, linewidth=0)

plt.plot(centers/10, mf_Ds_mean, '-', color='r', label='D')
plt.fill_between(centers/10, mf_Ds_mean - mf_Ds_std, mf_Ds_mean + mf_Ds_std, color='r', alpha=0.2, linewidth=0)

plt.plot(centers/10, mf_Ws_mean, '-', color='g', label='W')
plt.fill_between(centers/10, mf_Ws_mean - mf_Ws_std, mf_Ws_mean + mf_Ws_std, color='g', alpha=0.2, linewidth=0)

# plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.ylabel('Mass fraction [-]')
plt.xlabel('COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.legend(frameon=False, loc='upper left')
plt.axvspan(lower_b_int/10, upper_b_int/10, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.xlim([0, 19])
plt.ylim([-0.1, 1.2])
# plt.ylim([0.99, 1.01])
plt.tight_layout()
plt.savefig('mass_frac_profile_err_scram.png', dpi=300, transparent=True)
plt.show()



