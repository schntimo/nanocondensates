"""
Simultaion analysis --- ENSURE THAT NO BROKEN MOLESCULES IN SIMULATION (doesn't account for periodic boundary conditions)
also assumes cubic box
                                                                        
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

path_struc = './Pep_1_sims/N2048/input-structure-random.data'
path_traj = './Pep_1_sims/N2048/pulltraj.lammpstrj'   
output_folder = './Pep_1_sims/N2048/'

range_frames = [1202, 6203]     # 1202: 50 ns equilibration
stride = 1
bin_width = 3             # bin width for histogram construction (Angstroms) (density)
bin_width_den = 0.1         # density bin width

n_bin_density = 25      # box_edge (500A) / n_bin = binsize (for creating grid)

peptide_length = 30

COM_reference_window = [20, 60]     # Angstroms, needs to be adapted 


# %% Load trajectory & compute COM distance of every atom & R_g

u = mda.Universe(path_struc, path_traj, topology_format="DATA", format="LAMMPSDUMP")
box_dim = u.dimensions[:3]
n_peptides = int(len(u.atoms)/peptide_length)

# get COM positions & distances
COM_list = []
COM_dist_list = []
Diam_list = []
for frame in tqdm(u.trajectory[range_frames[0]:range_frames[1]][::stride]):
    COM_frame = u.atoms.center_of_mass()
    Diam_list.append(u.atoms.radius_of_gyration()*2*np.sqrt(5/3))
    COM_list.append(COM_frame)    
    distances = np.sum((u.atoms.positions - COM_frame)**2, axis=1)**0.5
    COM_dist_list.append(distances)
COM = np.array(COM_list)
COM_dist = np.array(COM_dist_list)
Diam = np.mean(np.array(Diam_list))
Diam_std = np.std(np.array(Diam_list))


# %% Get densities vs COM distance (tryp, arg, aspar)

dens_unit_conv = 1.6605e-24/1e-24   # Da/A3 to mg/mL

n_bins = int(np.ceil(np.max(COM_dist)/bin_width))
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

for dist_frame in tqdm(COM_dist):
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
centers = (edges[1:] + edges[:-1])/2

centers_org = np.copy(centers)
    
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

mf_R = dens_R/dens_tot
mf_D = dens_D/dens_tot 
mf_W = dens_W/dens_tot 

# %% Plotting densities

# get reference densities & define interfacial region (through total density 5-95 %, 5 A buffer)
mask_ref = (centers > COM_reference_window[0]) & (centers < COM_reference_window[1])
dens_R_ref = np.mean(dens_R[mask_ref])
dens_D_ref = np.mean(dens_D[mask_ref])
dens_W_ref = np.mean(dens_W[mask_ref])
dens_tot_ref = np.mean(dens_tot[mask_ref])

mask_interface = (dens_tot/dens_tot_ref < 0.95) & (dens_tot/dens_tot_ref > 0.02) & (centers > COM_reference_window[0])
lower_b_int = centers[mask_interface][0]
upper_b_int = centers[mask_interface][-1]


plt.figure(figsize=(6,4))
plt.plot(centers/10, dens_R, '-', color='b', label='R')
plt.plot(centers/10, dens_D, '-', color='r', label='D')
plt.plot(centers/10, dens_W, '-', color='g', label='W')
# plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.ylabel('Density [g/mL]')
plt.xlabel('COM distance [nm]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.legend(frameon=False)
plt.axvspan(lower_b_int/10-0.5, upper_b_int/10+0.5, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.tight_layout()
plt.savefig(output_folder + 'fig1.png', dpi=300, transparent=True)
plt.show()

plt.figure(figsize=(6,4))
plt.plot(centers/10, dens_R, '-', color='b', label='R')
plt.plot(centers/10, dens_D, '-', color='r', label='D')
plt.plot(centers/10, dens_W, '-', color='g', label='W')
# plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.xlim([5, 13])
plt.ylabel('Density [g/mL]')
plt.xlabel('COM distance [nm]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.legend(frameon=False)
plt.axvspan(lower_b_int/10-0.5, upper_b_int/10+0.5, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.tight_layout()
plt.savefig(output_folder + 'fig1b.png', dpi=300, transparent=True)
plt.show()

plt.figure(figsize=(6,4))
plt.plot(centers/10, mf_R, '-', color='b', label='R')
plt.plot(centers/10, mf_D, '-', color='r', label='D')
plt.plot(centers/10, mf_W, '-', color='g', label='W')
plt.ylabel('Mass fraction [-]')
plt.xlabel('COM distance [nm]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.legend(frameon=False)
plt.axvspan(lower_b_int/10-0.5, upper_b_int/10+0.5, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.tight_layout()
plt.savefig(output_folder + 'fig2.png', dpi=300, transparent=True)
plt.show()


plt.figure(figsize=(6,4))
plt.plot(centers/10, dens_R/dens_R_ref, '-', color='b', label='R')
plt.plot(centers/10, dens_D/dens_D_ref, '-', color='r', label='D')
plt.plot(centers/10, dens_W/dens_W_ref, '-', color='g', label='W')
# plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.ylabel(r'c / c$_{\text{dense}}$')
plt.xlabel('COM distance [nm]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.legend(frameon=False)
plt.axvspan(lower_b_int/10-0.5, upper_b_int/10+0.5, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.tight_layout()
plt.savefig(output_folder + 'fig1c.png', dpi=300, transparent=True)
plt.show()


# %% Analyzing chain conformation vs COM distance

charges = u.residues[0].atoms.charges

bins =  np.linspace(0, box_dim[0], n_bin_density+1)
volume_bin = (box_dim[0]/n_bin_density)**3  #A
centers = (bins[1:] + bins[:-1])/2

def calc_density(positions, bins=bins, volume_bin=volume_bin, masses=u.atoms.masses):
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


# get chain properties 
Local_dens_residues_list = []
R_g_list = []
cos_ang2_list = []
DipoleM_list = []

for frame in tqdm(u.trajectory[range_frames[0]:range_frames[1]][::stride]):
    COM_frame = u.atoms.center_of_mass()
    COM_coords_residues_frame = np.array([res.atoms.center_of_mass() for res in u.residues])
    COM_distances_frame = np.sum((COM_coords_residues_frame - COM_frame)**2, axis=1)**0.5
    
    den_raw = calc_density(u.atoms.positions)
    den_COM_res = smooth_interpol(den_raw, COM_coords_residues_frame)
    Local_dens_residues_list.append(den_COM_res)
       
    R_g_frame = np.array([res.atoms.radius_of_gyration() for res in u.residues])
    R_g_list.append(R_g_frame)
    
    dipoleM_vectors = np.array([np.sum((res.atoms.positions - res.atoms.center_of_mass())*np.tile(charges, (3, 1)).T, axis=0) for idx_res, res in enumerate(u.residues)])
    dipole_M_frame = np.sum(dipoleM_vectors**2, axis=1)**0.5
    DipoleM_list.append(dipole_M_frame)
    
    term_res_vectors = np.array([(res.atoms[0].position - res.atoms[-1].position) for res in u.residues])
    COM_vector = np.array([(res.atoms.center_of_mass() - COM_frame) for res in u.residues])
    cos_ang = np.sum(COM_vector*term_res_vectors, axis=1)/(np.sum(COM_vector*COM_vector, axis=1)**0.5*np.sum(term_res_vectors*term_res_vectors, axis=1)**0.5)
    cos_ang2_list.append(cos_ang**2)

    
Local_dens_residues = np.hstack(Local_dens_residues_list)
Local_dens_residues[np.where(Local_dens_residues < 0)] = 0  # correct smoothing artifacts

R_g = np.hstack(R_g_list)
cos_ang2 = np.hstack(cos_ang2_list)
DipoleM = np.hstack(DipoleM_list)   

# Perform binning & averaging
edges_den = np.arange(start=0, stop=1.7, step=bin_width_den)
centers_den = (edges_den[1:] + edges_den[:-1])/2

inds = np.digitize(Local_dens_residues, edges_den) - 1

# Compute mean and standard deviation of y in each bin
Rg_means = []
Rg_stds = []
cos2_means = []
cos2_stds = []
DipoleM_means = []
DipoleM_stds = []
for i in range(len(centers_den)):
    R_gs = R_g[inds == i]
    cos2s = cos_ang2[inds == i]
    DipoleMs = DipoleM[inds == i]

    if len(R_gs) > 0:
        Rg_means.append(np.mean(R_gs))
        Rg_stds.append(np.std(R_gs))
    else:
        Rg_means.append(np.nan)
        Rg_stds.append(np.nan)
        
    if len(cos2s) > 0:
        cos2_means.append(np.mean(cos2s))
        cos2_stds.append(np.std(cos2s))
    else:
        cos2_means.append(np.nan)
        cos2_stds.append(np.nan)

    if len(DipoleMs) > 0:
        DipoleM_means.append(np.mean(DipoleMs))
        DipoleM_stds.append(np.std(DipoleMs))
    else:
        DipoleM_means.append(np.nan)
        DipoleM_stds.append(np.nan)


# %% Plot chain conformation analysis

plt.figure(figsize=(6, 4))
plt.errorbar(
    centers_den,
    np.array(Rg_means) / 10,
    yerr=Rg_stds,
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
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
plt.errorbar(
    centers_den,
    cos2_means,
    yerr=cos2_stds,
    fmt='o-',                   # circle markers + solid line
    color='black',              # line color
    ecolor='black',             # error-bar color
    elinewidth=0.8,             # thinner error bars
    capsize=2,                  # reasonable cap size
    capthick=0.6,               # cap thickness
    markerfacecolor='g',      # fill color for markers
    markeredgecolor='black',    # edge color for markers
    markeredgewidth=0.8         # edge thickness for markers
)
plt.xlabel(r'$c_{tot}$ [g/mL]')
plt.gca().invert_xaxis()
plt.ylabel(r'cos$^2$($\theta$) [-]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.tight_layout()
plt.show()


plt.figure(figsize=(6, 4))
plt.errorbar(
    centers_den,
    DipoleM_means,
    yerr=DipoleM_stds,
    fmt='o-',                   # circle markers + solid line
    color='black',              # line color
    ecolor='black',             # error-bar color
    elinewidth=0.8,             # thinner error bars
    capsize=2,                  # reasonable cap size
    capthick=0.6,               # cap thickness
    markerfacecolor='b',      # fill color for markers
    markeredgecolor='black',    # edge color for markers
    markeredgewidth=0.8         # edge thickness for markers
)
plt.xlabel(r'$c_{tot}$ [g/mL]')
plt.gca().invert_xaxis()
plt.ylabel(r'Dipole moment [e Å]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.tight_layout()
plt.show()


# %% save final results

results_path = output_folder + 'results_v2.pkl'

result_list = [Diam,
               Diam_std,
               centers_org,
               dens_R,
               dens_R_std,
               dens_D,  #5
               dens_D_std,
               dens_W,
               dens_W_std,
               dens_tot,
               dens_tot_std, #10
               dens_R_ref,
               dens_D_ref,
               dens_W_ref,
               dens_tot_ref,
               mf_R,    #15
               mf_D,
               mf_W,
               Rg_means,
               Rg_stds,
               cos2_means, #20
               cos2_stds,
               DipoleM_means,
               DipoleM_stds,       
               centers_den,
               ]
    
with open(results_path, 'wb') as f:
    pickle.dump(result_list, f)
    




