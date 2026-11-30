"""
Simultaion analysis --- ENSURE THAT NO BROKEN MOLESCULES IN SIMULATION (doesn't account for periodic boundary conditions)

"""

# import mdtraj as md
import numpy as np
import matplotlib.pyplot as plt

import matplotlib
import matplotlib.colors as mcolors

from sklearn.cluster import DBSCAN
from itertools import product

import MDAnalysis as mda
from MDAnalysis.analysis import pca, rms, align, distances

from scipy.ndimage import map_coordinates

from tqdm import tqdm

import pickle

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Verdana']
matplotlib.rcParams['font.size'] = 12  # Adjust the size as needed

# %% Inputs

path_struc = './Pep_1_sims/N2048/input-structure_with_beads.data'
path_traj = './Pep_1_sims/N2048/pe.dump'   
output_folder = './Pep_1_sims/N2048/'
n_peptides = 2048

bin_width_den = 0.1         # density bin width

stride = 1
range_frames = [240, 1240]  

bin_width = 3
bin_width_den = 0.1         # density bin width

n_bin_density = 25      # box_edge (500A) / n_bin = binsize (for creating grid)


# %% Load trajectory & compute COM distance of every atom & R_g

u = mda.Universe(path_struc, path_traj, topology_format="DATA", format="LAMMPSDUMP", additional_columns=['c_pecom'])
box_dim = u.dimensions[:3]

bins =  np.linspace(0, box_dim[0], n_bin_density+1)
volume_bin = (box_dim[0]/n_bin_density)**3  #A
centers = (bins[1:] + bins[:-1])/2

def calc_density(positions, bins=bins, volume_bin=volume_bin, masses=u.select_atoms('not type 1').masses):
    h, _ = np.histogramdd(
        positions,
        bins=[bins, bins, bins],
        density=False,
        weights=masses
    )
    den_raw = h/volume_bin*1.66054

    return den_raw

def smooth_interpol(den_raw, coordinates, order=2, centers=centers):
    spacing_c = centers[1]-centers[0]
    coordinates_interp = (coordinates.T - centers[0])/spacing_c
    
    den_COM_res = map_coordinates(den_raw, coordinates_interp, order=order, prefilter=True)
    
    return den_COM_res

idx_type1 = u.select_atoms('type 1').ix

# get chain properties vs COM distance
Local_dens_type_1 = []
all_COM_dist_1 = []
all_COM_dist_cluster = []
all_PE = []
for frame in tqdm(u.trajectory[range_frames[0]:range_frames[1]][::stride]):
    COM_frame = u.select_atoms('not type 1').center_of_mass()
    
    COM_vectors = u.select_atoms('type 1').positions - COM_frame
    COM_dist_1 = np.sum((COM_vectors)**2, axis=1)**0.5
 
    all_COM_dist_1.extend(COM_dist_1)
    
    distances_clus = np.sum((u.select_atoms('not type 1').positions - COM_frame)**2, axis=1)**0.5
    all_COM_dist_cluster.append(distances_clus)
    
    # local density of type 1 beads
    den_raw = calc_density(u.select_atoms('not type 1').positions)
    den_COM_res = smooth_interpol(den_raw, u.select_atoms('type 1').positions)
    Local_dens_type_1.extend(den_COM_res)
    
    # pe of beads
    pe = frame.data['c_pecom'][idx_type1]*2
    all_PE.extend(pe)
    
    
Local_dens_type_1 = np.array(Local_dens_type_1)
all_COM_dist_1 = np.array(all_COM_dist_1)
all_PE = np.array(all_PE)

unit_conv = 4184/(6.022e23*1.6022e-19)*1e3   # mV
all_Pot = all_PE*unit_conv
Local_dens_type_1[np.where(Local_dens_type_1 < 0)] = 0  # correct smoothing artifacts


# %% Get density profiles
dens_unit_conv = 1.6605e-24/1e-24   # Da/A3 to mg/mL

n_bins = int(np.ceil(np.max(all_COM_dist_cluster)/bin_width))
max_hist = n_bins*bin_width

idx_R = u.select_atoms('type 5').indices
idx_D = u.select_atoms('type 7').indices
idx_W = u.select_atoms('type 13').indices

mass_R = u.select_atoms('type 5').masses[0]
mass_D = u.select_atoms('type 7').masses[0]
mass_W = u.select_atoms('type 13').masses[0]

# construct histograms
counts_R_list = []
counts_D_list = []
counts_W_list = []

for dist_frame in tqdm(all_COM_dist_cluster):
    COM_dist_frame_R = dist_frame[idx_R]
    COM_dist_frame_D = dist_frame[idx_D]
    COM_dist_frame_W = dist_frame[idx_W]
    
    hist_R, edges = np.histogram(COM_dist_frame_R, bins=n_bins, range=(0, max_hist))
    hist_D, _ = np.histogram(COM_dist_frame_D, bins=n_bins, range=(0, max_hist))
    hist_W, _ = np.histogram(COM_dist_frame_W, bins=n_bins, range=(0, max_hist))
    
    counts_R_list.append(hist_R)
    counts_D_list.append(hist_D)
    counts_W_list.append(hist_W)
    
volumes_bins = 4/3*np.pi*(edges[1:]**3 - edges[:-1]**3)
centers_com = (edges[1:] + edges[:-1])/2
    
counts_R = np.array(counts_R_list)
counts_D = np.array(counts_D_list)
counts_W = np.array(counts_W_list)

dens_R = np.mean(counts_R*mass_R , axis=0)/volumes_bins*dens_unit_conv
dens_R_std = np.std(counts_R*mass_R , axis=0)/volumes_bins*dens_unit_conv
dens_D = np.mean(counts_D*mass_D , axis=0)/volumes_bins*dens_unit_conv
dens_D_std = np.std(counts_D*mass_D , axis=0)/volumes_bins*dens_unit_conv
dens_W = np.mean(counts_W*mass_W , axis=0)/volumes_bins*dens_unit_conv
dens_W_std = np.std(counts_W*mass_W , axis=0)/volumes_bins*dens_unit_conv
dens_tot = np.mean(counts_R*mass_R + counts_D*mass_D + counts_W*mass_W, axis=0)/volumes_bins*dens_unit_conv
dens_tot_std = np.std(counts_R*mass_R + counts_D*mass_D + counts_W*mass_W, axis=0)/volumes_bins*dens_unit_conv

plt.figure(figsize=(6,4))
# plt.plot(centers/10, dens_R/dens_R_ref, '-', color='b', label='R')
# plt.plot(centers/10, dens_D/dens_D_ref, '-', color='r', label='D')
# plt.plot(centers/10, dens_W/dens_W_ref, '-', color='g', label='W')
plt.plot(centers_com/10, dens_tot, '-', color='k', label='Total')
plt.ylabel(r'c / c$_{\text{dense}}$')
plt.xlabel('COM distance [nm]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(output_folder + 'fig1c.png', dpi=300, transparent=True)
plt.show()

# %% Binning & averaging 
# Perform binning & averaging
edges_den = np.arange(start=0, stop=2.0, step=bin_width_den)
centers_den = (edges_den[1:] + edges_den[:-1])/2

inds = np.digitize(Local_dens_type_1, edges_den) - 1

# Compute mean and standard deviation of y in each bin
all_Pot_means = []
all_Pot_stds = []
for i in tqdm(range(len(centers_den))):
    Pot = all_Pot[inds == i]

    if len(Pot) > 0:
        all_Pot_means.append(np.mean(Pot))
        all_Pot_stds.append(np.std(Pot))
    else:
        all_Pot_means.append(np.nan)
        all_Pot_stds.append(np.nan)
        
all_Pot_means = np.array(all_Pot_means)
all_Pot_stds = np.array(all_Pot_stds)


# %% Initial Efield plot

plt.figure(figsize=(6, 4))
plt.errorbar(
    centers_den,
    all_Pot_means,
    yerr=all_Pot_stds,
    fmt='o-',                   # circle markers + solid line
    color='black',              # line color
    ecolor='black',             # error-bar color
    elinewidth=0.8,             # thinner error bars
    capsize=2,                  # reasonable cap size
    capthick=0.6,               # cap thickness
    markerfacecolor='red',      # fill color for markers
    markeredgecolor='black',    # edge color for markers
    markeredgewidth=0.8         # edge thickness for markers
)
plt.xlabel(r'$c_{tot}$ [g/mL]')
plt.gca().invert_xaxis()
plt.ylabel('Radius of gyration [nm]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.ylim([-10, 70])
plt.tight_layout()
plt.show()


# %%  Save results

results_path = output_folder + 'results_pot.pkl'

result_list = [centers_com,
               dens_tot,
               centers_den,
               all_Pot_means,
               all_Pot_stds,
               ]
    
with open(results_path, 'wb') as f:
    pickle.dump(result_list, f)
    
    















