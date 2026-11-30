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

path_struc = './Mut/Interfacial_struct/v1/N4/input-structure-random.dat'
path_traj = './Mut/Interfacial_struct/v1/N4/pulltraj.lammpstrj'   
output_folder = './Mut/Interfacial_struct/v1/N4/'

range_frames = [1200, 6200]     # 1202: 60 ns equilibration
stride = 1
bin_width = 3             # bin width for histogram construction (Angstroms) (density)
bin_width_den = 0.075         # density bin width

n_bin_density = 12     # 4/16/64: 600/12 = 50  256: 1000/20 = 50, ADAPT!!

peptide_length = 528

id_LCD1 = (0, 50)          #python indexing, use for COM comp
id_LCD2 = (478, 528)        #python indexing


# %% Load trajectory & compute COM distance of every atom & R_g

print(output_folder)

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

idx_K = u.select_atoms('type 3').indices
idx_R = u.select_atoms('type 5').indices

idx_D = u.select_atoms('type 7').indices
idx_E = u.select_atoms('type 8').indices

idx_Y = u.select_atoms('type 9').indices
idx_W = u.select_atoms('type 13').indices
idx_F = u.select_atoms('type 14').indices


mass_K = u.select_atoms('type 3').masses[0]
mass_R = u.select_atoms('type 5').masses[0]

mass_D = u.select_atoms('type 7').masses[0]
mass_E = u.select_atoms('type 8').masses[0]

mass_Y = u.select_atoms('type 9').masses[0]
mass_W = u.select_atoms('type 13').masses[0]
mass_F = u.select_atoms('type 14').masses[0]


# construct histograms
counts_K_list = []
counts_R_list = []

counts_D_list = []
counts_E_list = []

counts_Y_list = []
counts_W_list = []
counts_F_list = []

for dist_frame in tqdm(COM_dist):
    COM_dist_frame_K = dist_frame[idx_K]
    COM_dist_frame_R = dist_frame[idx_R]
    
    COM_dist_frame_D = dist_frame[idx_D]
    COM_dist_frame_E = dist_frame[idx_E]
    
    COM_dist_frame_Y = dist_frame[idx_Y]
    COM_dist_frame_W = dist_frame[idx_W]
    COM_dist_frame_F = dist_frame[idx_F]
    
    
    hist_K, edges = np.histogram(COM_dist_frame_K, bins=n_bins, range=(0, max_hist))
    hist_R, edges = np.histogram(COM_dist_frame_R, bins=n_bins, range=(0, max_hist))
    
    hist_D, _ = np.histogram(COM_dist_frame_D, bins=n_bins, range=(0, max_hist))
    hist_E, _ = np.histogram(COM_dist_frame_E, bins=n_bins, range=(0, max_hist))
    
    hist_Y, _ = np.histogram(COM_dist_frame_Y, bins=n_bins, range=(0, max_hist))
    hist_W, _ = np.histogram(COM_dist_frame_W, bins=n_bins, range=(0, max_hist))
    hist_F, _ = np.histogram(COM_dist_frame_F, bins=n_bins, range=(0, max_hist))
    
    
    counts_K_list.append(hist_K)
    counts_R_list.append(hist_R)
    
    counts_D_list.append(hist_D)
    counts_E_list.append(hist_E)
    
    counts_Y_list.append(hist_Y)
    counts_W_list.append(hist_W)
    counts_F_list.append(hist_F)
    
volumes_bins = 4/3*np.pi*(edges[1:]**3 - edges[:-1]**3)
centers = (edges[1:] + edges[:-1])/2
    

counts_K = np.array(counts_K_list)
counts_R = np.array(counts_R_list)

counts_D = np.array(counts_D_list)
counts_E = np.array(counts_E_list)

counts_Y = np.array(counts_Y_list)
counts_W = np.array(counts_W_list)
counts_F = np.array(counts_F_list)

dens_K = np.mean(counts_K*mass_K , axis=0)/volumes_bins*dens_unit_conv
dens_K_std = np.std(counts_K*mass_K , axis=0)/volumes_bins*dens_unit_conv
dens_R = np.mean(counts_R*mass_R , axis=0)/volumes_bins*dens_unit_conv
dens_R_std = np.std(counts_R*mass_R , axis=0)/volumes_bins*dens_unit_conv

dens_D = np.mean(counts_D*mass_D , axis=0)/volumes_bins*dens_unit_conv
dens_D_std = np.std(counts_D*mass_D , axis=0)/volumes_bins*dens_unit_conv
dens_E = np.mean(counts_E*mass_E , axis=0)/volumes_bins*dens_unit_conv
dens_E_std = np.std(counts_E*mass_E , axis=0)/volumes_bins*dens_unit_conv

dens_Y = np.mean(counts_Y*mass_Y , axis=0)/volumes_bins*dens_unit_conv
dens_Y_std = np.std(counts_Y*mass_Y , axis=0)/volumes_bins*dens_unit_conv
dens_W = np.mean(counts_W*mass_W , axis=0)/volumes_bins*dens_unit_conv
dens_W_std = np.std(counts_W*mass_W , axis=0)/volumes_bins*dens_unit_conv
dens_F = np.mean(counts_F*mass_F , axis=0)/volumes_bins*dens_unit_conv
dens_F_std = np.std(counts_F*mass_F , axis=0)/volumes_bins*dens_unit_conv

dens_pos = np.mean(counts_K*mass_K + counts_R*mass_R, axis=0)/volumes_bins*dens_unit_conv
dens_pos_std = np.std(counts_K*mass_K + counts_R*mass_R, axis=0)/volumes_bins*dens_unit_conv

dens_neg = np.mean(counts_D*mass_D + counts_E*mass_E, axis=0)/volumes_bins*dens_unit_conv
dens_neg_std = np.std(counts_D*mass_D + counts_E*mass_E, axis=0)/volumes_bins*dens_unit_conv

dens_aro = np.mean(counts_Y*mass_Y + counts_W*mass_W + counts_F*mass_F, axis=0)/volumes_bins*dens_unit_conv
dens_aro_std = np.std(counts_Y*mass_Y + counts_W*mass_W + counts_F*mass_F, axis=0)/volumes_bins*dens_unit_conv



# %% Plotting densities

COM_reference_window = [20, 70]     # Angstroms
# get reference densities & define interfacial region (through total density 5-95 %, 5 A buffer)
mask_ref = (centers > COM_reference_window[0]) & (centers < COM_reference_window[1])
dens_pos_ref = np.mean(dens_pos[mask_ref])
dens_neg_ref = np.mean(dens_neg[mask_ref])
dens_aro_ref = np.mean(dens_aro[mask_ref])

plt.figure(figsize=(6,4))
plt.plot(centers/10, dens_pos, '-', color='b', label='positive')
plt.plot(centers/10, dens_neg, '-', color='r', label='negative')
plt.plot(centers/10, dens_aro, '-', color='g', label='aromatic')
plt.ylabel('Density [g/mL]')
plt.xlabel('COM distance [nm]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.legend(frameon=False)
# plt.axvspan(10, 15, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.tight_layout()
plt.savefig(output_folder + 'fig1.png', dpi=300, transparent=True)
plt.show()


plt.figure(figsize=(6,4))
plt.plot(centers/10, dens_pos/dens_pos_ref, '-', color='b', label='positive')
plt.plot(centers/10, dens_neg/dens_neg_ref, '-', color='r', label='negative')
plt.plot(centers/10, dens_aro/dens_aro_ref, '-', color='g', label='aromatic')
# plt.plot(centers/10, dens_tot, '-', color='k', label='Total')
plt.ylabel(r'c / c$_{\text{dense}}$')
plt.xlabel('COM distance [nm]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.xlim([0, 28])
plt.legend(frameon=False)
# plt.axvspan(lower_b_int/10-0.5, upper_b_int/10+0.5, color=mcolors.CSS4_COLORS['gold'], alpha=0.3)
plt.tight_layout()
plt.savefig(output_folder + 'fig1c.png', dpi=300, transparent=True)
plt.show()


# %% Analyzing chain conformation 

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
cos_com_ang2_list = []
cos_cLCD_ang2_list = []

for frame in tqdm(u.trajectory[range_frames[0]:range_frames[1]][::stride]):
    COM_frame = u.atoms.center_of_mass()
    COM_coords_residues_frame = np.array([res.atoms.center_of_mass() for res in u.residues])
    COM_distances_frame = np.sum((COM_coords_residues_frame - COM_frame)**2, axis=1)**0.5
    
    den_raw = calc_density(u.atoms.positions)
    den_COM_res = smooth_interpol(den_raw, COM_coords_residues_frame)
    Local_dens_residues_list.append(den_COM_res)
       
    R_g_frame = np.array([res.atoms.radius_of_gyration() for res in u.residues])
    R_g_list.append(R_g_frame)
    
    term_res_vectors = np.array([(res.atoms[0].position - res.atoms[-1].position) for res in u.residues])
    COM_vector = np.array([(res.atoms.center_of_mass() - COM_frame) for res in u.residues])
    cos_ang = np.sum(COM_vector*term_res_vectors, axis=1)/(np.sum(COM_vector*COM_vector, axis=1)**0.5*np.sum(term_res_vectors*term_res_vectors, axis=1)**0.5)
    cos_ang2_list.append(cos_ang**2)
    
    LCD_vector = np.array([(res.atoms[id_LCD1[0]:id_LCD1[1]].center_of_mass() - res.atoms[id_LCD2[0]:id_LCD2[1]].center_of_mass()) for res in u.residues])
    cos_ang_com = np.sum(COM_vector*LCD_vector, axis=1)/(np.sum(COM_vector*COM_vector, axis=1)**0.5*np.sum(LCD_vector*LCD_vector, axis=1)**0.5)
    cos_com_ang2_list.append(cos_ang_com**2)
    
    C_ter_LCD_vector = np.array([(res.atoms[id_LCD2[0]:id_LCD2[1]][0].position - res.atoms[id_LCD2[0]:id_LCD2[1]][-1].position) for res in u.residues])
    cos_ang_cLCD = np.sum(COM_vector*C_ter_LCD_vector, axis=1)/(np.sum(COM_vector*COM_vector, axis=1)**0.5*np.sum(C_ter_LCD_vector*C_ter_LCD_vector, axis=1)**0.5)
    cos_cLCD_ang2_list.append(cos_ang_cLCD**2)

Local_dens_residues = np.hstack(Local_dens_residues_list)
Local_dens_residues[np.where(Local_dens_residues < 0)] = 0  # correct smoothing artifacts

R_g = np.hstack(R_g_list)
cos_ang2 = np.hstack(cos_ang2_list)
cos_com_ang2 = np.hstack(cos_com_ang2_list)
cos_cLCD_ang2 = np.hstack(cos_cLCD_ang2_list)

# Perform binning & averaging
edges_den = np.arange(start=0, stop=1.7, step=bin_width_den)
centers_den = (edges_den[1:] + edges_den[:-1])/2

inds = np.digitize(Local_dens_residues, edges_den) - 1

# Compute mean and standard deviation of y in each bin
Rg_means = []
Rg_stds = []
cos2_means = []
cos2_stds = []
cos2_com_means = []
cos2_com_stds = []
cos2_cLCD_means = []
cos2_cLCD_stds = []
for i in range(len(centers_den)):
    R_gs = R_g[inds == i]
    cos2s = cos_ang2[inds == i]
    cos2s_com = cos_com_ang2[inds == i]
    cos2s_cLCD = cos_cLCD_ang2[inds == i]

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
    
    if len(cos2s_com) > 0:
        cos2_com_means.append(np.mean(cos2s_com))
        cos2_com_stds.append(np.std(cos2s_com))
    else:
        cos2_com_means.append(np.nan)
        cos2_com_stds.append(np.nan)
        
    if len(cos2s_cLCD) > 0:
        cos2_cLCD_means.append(np.mean(cos2s_cLCD))
        cos2_cLCD_stds.append(np.std(cos2s_cLCD))
    else:
        cos2_cLCD_means.append(np.nan)
        cos2_cLCD_stds.append(np.nan)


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
    cos2_com_means,
    yerr=cos2_com_stds,
    fmt='o-',                   # circle markers + solid line
    color='black',              # line color
    ecolor='black',             # error-bar color
    elinewidth=0.8,             # thinner error bars
    capsize=2,                  # reasonable cap size
    capthick=0.6,               # cap thickness
    markerfacecolor='m',      # fill color for markers
    markeredgecolor='black',    # edge color for markers
    markeredgewidth=0.8         # edge thickness for markers
)
plt.xlabel(r'$c_{tot}$ [g/mL]')
plt.gca().invert_xaxis()
plt.ylabel(r'cos$^2$($\theta$) (COM) [-]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
plt.errorbar(
    centers_den,
    cos2_cLCD_means,
    yerr=cos2_cLCD_stds,
    fmt='o-',                   # circle markers + solid line
    color='black',              # line color
    ecolor='black',             # error-bar color
    elinewidth=0.8,             # thinner error bars
    capsize=2,                  # reasonable cap size
    capthick=0.6,               # cap thickness
    markerfacecolor='y',      # fill color for markers
    markeredgecolor='black',    # edge color for markers
    markeredgewidth=0.8         # edge thickness for markers
)
plt.xlabel(r'$c_{tot}$ [g/mL]')
plt.gca().invert_xaxis()
plt.ylabel(r'cos$^2$($\theta$) (C-term LCD only) [-]')
plt.title(f'$N_{{\\mathrm{{pep}}}} = {n_peptides:.0f}$')
plt.tight_layout()
plt.show()


# %% save final results

results_path = output_folder + 'results_FUS_v2.pkl'

result_list = [Diam,
               Diam_std,
               centers,
               dens_K,
               dens_K_std,
               dens_R,      #5
               dens_R_std,
               dens_D,  
               dens_D_std,
               dens_E,  
               dens_E_std,  #10
               dens_Y,
               dens_Y_std,
               dens_W,
               dens_W_std,
               dens_F,      #15
               dens_F_std,
               dens_pos,
               dens_pos_std, 
               dens_neg,
               dens_neg_std, #20
               dens_aro,
               dens_aro_std, 
               Rg_means,
               Rg_stds,
               cos2_means,  #25
               cos2_stds,  
               centers_den,
               cos2_com_means,
               cos2_com_stds,
               cos2_cLCD_means,
               cos2_cLCD_stds,
               ]
    
with open(results_path, 'wb') as f:
    pickle.dump(result_list, f)
    

