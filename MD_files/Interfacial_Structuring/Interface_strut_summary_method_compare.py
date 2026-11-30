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

path_replicates_block_dens_ana = [                                        
                'Pep_1_sims/N1024/results_v2.pkl',
                'Pep_1_sims/N1024_v2/results_v2.pkl',
                'Pep_1_sims/N1024_v3/results_v2.pkl',
                ]

path_replicates_block_com_ana = [                                        
                'Pep_1_sims/N1024/results_v3.pkl',
                'Pep_1_sims/N1024_v2/results_v3.pkl',
                'Pep_1_sims/N1024_v3/results_v3.pkl',
                ]

path_replicates_scram_dens_ana = [                                        
                'Pep_2_sims/N1024/results_v2.pkl',
                'Pep_2_sims/N1024_v2/results_v2.pkl',
                'Pep_2_sims/N1024_v3/results_v2.pkl',
                ]

path_replicates_scram_com_ana = [                                        
                'Pep_2_sims/N1024/results_v3.pkl',
                'Pep_2_sims/N1024_v2/results_v3.pkl',
                'Pep_2_sims/N1024_v3/results_v3.pkl',
                ]

bulk_density_block = 1.19
bulk_density_scram = 1.14
bound_rel_dens = [0.3, 1.1]

figsize = (4.5,2.5)


# %% Read results

all_dat_block_dens = []
for path in path_replicates_block_dens_ana:
    with open(path, 'rb') as f:
        data = pickle.load(f)
        all_dat_block_dens.append(data)

all_dat_block_com = []
for path in path_replicates_block_com_ana:
    with open(path, 'rb') as f:
        data = pickle.load(f)
        all_dat_block_com.append(data)
        

all_dat_scram_dens = []
for path in path_replicates_scram_dens_ana:
    with open(path, 'rb') as f:
        data = pickle.load(f)
        all_dat_scram_dens.append(data)

all_dat_scram_com = []
for path in path_replicates_scram_com_ana:
    with open(path, 'rb') as f:
        data = pickle.load(f)
        all_dat_scram_com.append(data)
        

# %% Orientation analysis plots: block

den_data = copy.copy(all_dat_block_dens)
com_data = copy.copy(all_dat_block_com)

# com-based analysis
min_len = np.min([len(value[2]) for value in com_data])

centers = []
Rgs_com = []
cos2_com = []
DipoleM_com = []
Rgs_center = []
cos2_center = []
DipoleM_center = []

for dat in com_data: 
    centers.append(np.array(dat[2])[:min_len])
    Rgs_com.append(np.array(dat[18])[:min_len])
    cos2_com.append(np.array(dat[20])[:min_len])
    DipoleM_com.append(np.array(dat[22])[:min_len])
    Rgs_center.append(np.array(dat[24])[:min_len])
    cos2_center.append(np.array(dat[26])[:min_len])
    DipoleM_center.append(np.array(dat[28])[:min_len])
      
centers_mean = np.mean(centers, axis=0)
centers_std = np.std(centers, axis=0)
Rgs_com_mean = np.mean(Rgs_com, axis=0)
Rgs_com_std = np.std(Rgs_com, axis=0)
cos2_com_mean = np.mean(cos2_com, axis=0)
cos2_com_std = np.std(cos2_com, axis=0)
DipoleM_com_mean = np.mean(DipoleM_com, axis=0)
DipoleM_com_std = np.std(DipoleM_com, axis=0)
Rgs_center_mean = np.mean(Rgs_center, axis=0)
Rgs_center_std = np.std(Rgs_center, axis=0)
cos2_center_mean = np.mean(cos2_center, axis=0)
cos2_center_std = np.std(cos2_center, axis=0)
DipoleM_center_mean = np.mean(DipoleM_center, axis=0)
DipoleM_center_std = np.std(DipoleM_center, axis=0)

if np.max(centers_std) > 0:
    raise ValueError('bin centers dont match')
    
centers = centers_mean

# density-based analysis
centers_den = []
Rgs_den = []
cos2_den = []
for i_dat, dat in enumerate(den_data):
    
    repl_cent_den_rel = np.array(dat[24])/bulk_density_block
    mask_den = (repl_cent_den_rel > bound_rel_dens[0]) & (repl_cent_den_rel < bound_rel_dens[1])  
    
    centers_den.append(repl_cent_den_rel[mask_den])
    Rgs_den.append(np.array(dat[18])[mask_den])
    cos2_den.append(np.array(dat[20])[mask_den])
    
centers_den_mean = np.mean(centers_den, axis=0)
centers_den_std = np.std(centers_den, axis=0)
Rgs_den_mean = np.mean(Rgs_den, axis=0)
Rgs_den_std = np.std(Rgs_den, axis=0)
cos2_den_mean = np.mean(cos2_den, axis=0)
cos2_den_std = np.std(cos2_den, axis=0)
    
if np.max(centers_den_std) > 1e-6:
    raise ValueError('bin centers dont match')



# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers/10, Rgs_com_mean/10, '-', color='c', label='R', markersize=5)
plt.fill_between(centers/10, Rgs_com_mean/10 - Rgs_com_std/10, Rgs_com_mean/10 + Rgs_com_std/10, color='c', alpha=0.2, linewidth=0)
plt.ylabel(r'$R_g$ [nm]')
plt.xlabel('Peptide COM - COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0, 18])
plt.ylim([1.1, 2.4])
# plt.ylim([0.99, 1.01])
plt.tight_layout()
plt.grid()
plt.savefig('Rg_com_block.png', dpi=300, transparent=True)
plt.show()

# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers/10, Rgs_center_mean/10, '-', color='c', label='R', markersize=5)
plt.fill_between(centers/10, Rgs_center_mean/10 - Rgs_center_std/10, Rgs_center_mean/10 + Rgs_center_std/10, color='c', alpha=0.2, linewidth=0)
plt.ylabel(r'$R_g$ [nm]')
plt.xlabel('Peptide center beads - COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0, 18])
plt.ylim([1.1, 2.4])
# plt.ylim([0.99, 1.01])
plt.tight_layout()
plt.grid()
plt.savefig('Rg_center_block.png', dpi=300, transparent=True)
plt.show()

# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers_den_mean, Rgs_den_mean/10, '-', color='c', label='R', markersize=5)
plt.fill_between(centers_den_mean, Rgs_den_mean/10 - Rgs_den_std/10, Rgs_den_mean/10 + Rgs_den_std/10, color='c', alpha=0.2, linewidth=0)
plt.ylabel(r'$R_g$ [nm]')
plt.xlabel(r'$c$ / $c_{\text{dense}}$')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0.3, 1.1])
plt.ylim([1.1, 2.4])
# plt.ylim([1.48, 1.52])
plt.gca().invert_xaxis()
plt.tight_layout()
plt.grid()
plt.savefig('Rg_den_block.png', dpi=300, transparent=True)
plt.show()


# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers/10, cos2_com_mean, '-', color='m', label='R', markersize=5)
plt.fill_between(centers/10, cos2_com_mean - cos2_com_std, cos2_com_mean + cos2_com_std, color='m', alpha=0.2, linewidth=0)
plt.ylabel(r'cos$^2$($\theta$)')
plt.xlabel('Peptide COM - COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0, 18])
plt.ylim([0.15, 0.9])
plt.tight_layout()
plt.grid()
plt.savefig('cos2_com_block.png', dpi=300, transparent=True)
plt.show()

# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers/10, cos2_center_mean, '-', color='m', label='R', markersize=5)
plt.fill_between(centers/10, cos2_center_mean - cos2_center_std, cos2_center_mean + cos2_center_std, color='m', alpha=0.2, linewidth=0)
plt.ylabel(r'cos$^2$($\theta$)')
plt.xlabel('Peptide center beads - COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0, 18])
plt.ylim([0.15, 0.9])
plt.tight_layout()
plt.grid()
plt.savefig('cos2_center_block.png', dpi=300, transparent=True)
plt.show()

# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers_den_mean, cos2_den_mean, '-', color='m', label='R', markersize=5)
plt.fill_between(centers_den_mean, cos2_den_mean - cos2_den_std, cos2_den_mean + cos2_den_std, color='m', alpha=0.2, linewidth=0)
plt.ylabel(r'cos$^2$($\theta$)')
plt.xlabel(r'$c$ / $c_{\text{dense}}$')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0.3, 1.1])
plt.ylim([0.15, 0.9])
# plt.ylim([1.48, 1.52])
plt.gca().invert_xaxis()
plt.tight_layout()
plt.grid()
plt.savefig('cos2_den_block.png', dpi=300, transparent=True)
plt.show()


# # plot with different conventions
# plt.figure(figsize=figsize)
# plt.plot(centers/10, DipoleM_com_mean/10, '-', color='k', label='R', markersize=5)
# plt.fill_between(centers/10, DipoleM_com_mean/10 - DipoleM_com_std/10, DipoleM_com_mean/10 + DipoleM_com_std/10, color='k', alpha=0.2, linewidth=0)
# plt.ylabel(r'Dipole moment [$e$ nm]')
# plt.xlabel('Peptide COM - COM distance [nm]')
# # plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
# plt.xlim([0, 18])
# plt.ylim([5, 35])
# plt.tight_layout()
# plt.grid()
# plt.savefig('DipoleM_com_block.png', dpi=300, transparent=True)
# plt.show()

# # plot with different conventions
# plt.figure(figsize=figsize)
# plt.plot(centers/10, DipoleM_center_mean/10, '-', color='k', label='R', markersize=5)
# plt.fill_between(centers/10, DipoleM_center_mean/10 - DipoleM_center_std/10, DipoleM_center_mean/10 + DipoleM_center_std/10, color='k', alpha=0.2, linewidth=0)
# plt.ylabel(r'Dipole moment [$e$ nm]')
# plt.xlabel('Peptide center beads - COM distance [nm]')
# # plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
# plt.xlim([0, 18])
# plt.ylim([5, 35])
# plt.tight_layout()
# plt.grid()
# plt.savefig('DipoleM_center_block.png', dpi=300, transparent=True)
# plt.show()


# %% Orientation analysis plots: scram

den_data = copy.copy(all_dat_scram_dens)
com_data = copy.copy(all_dat_scram_com)

# com-based analysis
min_len = np.min([len(value[2]) for value in com_data])

centers = []
Rgs_com = []
cos2_com = []
DipoleM_com = []
Rgs_center = []
cos2_center = []
DipoleM_center = []

for dat in com_data: 
    centers.append(np.array(dat[2])[:min_len])
    Rgs_com.append(np.array(dat[18])[:min_len])
    cos2_com.append(np.array(dat[20])[:min_len])
    DipoleM_com.append(np.array(dat[22])[:min_len])
    Rgs_center.append(np.array(dat[24])[:min_len])
    cos2_center.append(np.array(dat[26])[:min_len])
    DipoleM_center.append(np.array(dat[28])[:min_len])
      
centers_mean = np.mean(centers, axis=0)
centers_std = np.std(centers, axis=0)
Rgs_com_mean = np.mean(Rgs_com, axis=0)
Rgs_com_std = np.std(Rgs_com, axis=0)
cos2_com_mean = np.mean(cos2_com, axis=0)
cos2_com_std = np.std(cos2_com, axis=0)
DipoleM_com_mean = np.mean(DipoleM_com, axis=0)
DipoleM_com_std = np.std(DipoleM_com, axis=0)
Rgs_center_mean = np.mean(Rgs_center, axis=0)
Rgs_center_std = np.std(Rgs_center, axis=0)
cos2_center_mean = np.mean(cos2_center, axis=0)
cos2_center_std = np.std(cos2_center, axis=0)
DipoleM_center_mean = np.mean(DipoleM_center, axis=0)
DipoleM_center_std = np.std(DipoleM_center, axis=0)

if np.max(centers_std) > 0:
    raise ValueError('bin centers dont match')
    
centers = centers_mean

# density-based analysis
centers_den = []
Rgs_den = []
cos2_den = []
for i_dat, dat in enumerate(den_data):
    
    repl_cent_den_rel = np.array(dat[24])/bulk_density_scram
    mask_den = (repl_cent_den_rel > bound_rel_dens[0]) & (repl_cent_den_rel < bound_rel_dens[1])  
    
    centers_den.append(repl_cent_den_rel[mask_den])
    Rgs_den.append(np.array(dat[18])[mask_den])
    cos2_den.append(np.array(dat[20])[mask_den])
    
centers_den_mean = np.mean(centers_den, axis=0)
centers_den_std = np.std(centers_den, axis=0)
Rgs_den_mean = np.mean(Rgs_den, axis=0)
Rgs_den_std = np.std(Rgs_den, axis=0)
cos2_den_mean = np.mean(cos2_den, axis=0)
cos2_den_std = np.std(cos2_den, axis=0)
    
if np.max(centers_den_std) > 1e-6:
    raise ValueError('bin centers dont match')



# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers/10, Rgs_com_mean/10, '-', color='c', label='R', markersize=5)
plt.fill_between(centers/10, Rgs_com_mean/10 - Rgs_com_std/10, Rgs_com_mean/10 + Rgs_com_std/10, color='c', alpha=0.2, linewidth=0)
plt.ylabel(r'$R_g$ [nm]')
plt.xlabel('Peptide COM - COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0, 18])
plt.ylim([1.1, 2.4])
# plt.ylim([0.99, 1.01])
plt.tight_layout()
plt.grid()
plt.savefig('Rg_com_scram.png', dpi=300, transparent=True)
plt.show()

# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers/10, Rgs_center_mean/10, '-', color='c', label='R', markersize=5)
plt.fill_between(centers/10, Rgs_center_mean/10 - Rgs_center_std/10, Rgs_center_mean/10 + Rgs_center_std/10, color='c', alpha=0.2, linewidth=0)
plt.ylabel(r'$R_g$ [nm]')
plt.xlabel('Peptide center beads - COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0, 18])
plt.ylim([1.1, 2.4])
# plt.ylim([0.99, 1.01])
plt.tight_layout()
plt.grid()
plt.savefig('Rg_center_scram.png', dpi=300, transparent=True)
plt.show()

# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers_den_mean, Rgs_den_mean/10, '-', color='c', label='R', markersize=5)
plt.fill_between(centers_den_mean, Rgs_den_mean/10 - Rgs_den_std/10, Rgs_den_mean/10 + Rgs_den_std/10, color='c', alpha=0.2, linewidth=0)
plt.ylabel(r'$R_g$ [nm]')
plt.xlabel(r'$c$ / $c_{\text{dense}}$')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0.3, 1.1])
plt.ylim([1.1, 2.4])
# plt.ylim([1.48, 1.52])
plt.gca().invert_xaxis()
plt.tight_layout()
plt.grid()
plt.savefig('Rg_den_scram.png', dpi=300, transparent=True)
plt.show()


# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers/10, cos2_com_mean, '-', color='m', label='R', markersize=5)
plt.fill_between(centers/10, cos2_com_mean - cos2_com_std, cos2_com_mean + cos2_com_std, color='m', alpha=0.2, linewidth=0)
plt.ylabel(r'cos$^2$($\theta$)')
plt.xlabel('Peptide COM - COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0, 18])
plt.ylim([0.15, 0.9])
plt.tight_layout()
plt.grid()
plt.savefig('cos2_com_scram.png', dpi=300, transparent=True)
plt.show()

# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers/10, cos2_center_mean, '-', color='m', label='R', markersize=5)
plt.fill_between(centers/10, cos2_center_mean - cos2_center_std, cos2_center_mean + cos2_center_std, color='m', alpha=0.2, linewidth=0)
plt.ylabel(r'cos$^2$($\theta$)')
plt.xlabel('Peptide center beads - COM distance [nm]')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0, 18])
plt.ylim([0.15, 0.9])
plt.tight_layout()
plt.grid()
plt.savefig('cos2_center_scram.png', dpi=300, transparent=True)
plt.show()

# plot with different conventions
plt.figure(figsize=figsize)
plt.plot(centers_den_mean, cos2_den_mean, '-', color='m', label='R', markersize=5)
plt.fill_between(centers_den_mean, cos2_den_mean - cos2_den_std, cos2_den_mean + cos2_den_std, color='m', alpha=0.2, linewidth=0)
plt.ylabel(r'cos$^2$($\theta$)')
plt.xlabel(r'$c$ / $c_{\text{dense}}$')
# plt.title(r'$N_{\mathrm{pep}}$ = 1024  ($D$' + f' = {diam:.1f} nm)')
plt.xlim([0.3, 1.1])
plt.ylim([0.15, 0.9])
# plt.ylim([1.48, 1.52])
plt.gca().invert_xaxis()
plt.tight_layout()
plt.grid()
plt.savefig('cos2_den_scram.png', dpi=300, transparent=True)
plt.show()




