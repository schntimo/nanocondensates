"""
Assumes PS

"""


import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
import csv
from scipy.signal import find_peaks
from scipy import stats

import time # for testing purposes
from tqdm import tqdm

import MDAnalysis as mda
from MDAnalysis.analysis import pca, rms, align, distances
from MDAnalysis.lib.distances import augment_coordinates
from MDAnalysis.analysis.lineardensity import LinearDensity

# %% Inputs

folder_sims = './Final_runs/' 
path_sequence_files = './sequences.txt'
filename_out = "martini_results.csv"

n_ver = 3

Equilibration = 8.0             # us
nbins = 100  # for density profile
stride = 1   # potentially skip frames (>1) in density analysis

write_csv = True
filter_frames = False    

#%% Read sequences

sequences = []
sim_names = []

with open(path_sequence_files, 'r') as file:
    for line in file:
        parts = line.strip().split(': ')
        sequences.append(parts[1])
        sim_names.append(parts[0])


all_folders = []
for i, name in enumerate(sim_names):
    full_path = folder_sims + name + '/'
    all_folders.append(full_path)



# %% Functions



def count_peaks(x_full, inst_rho_full, plotting=False, label='n/a'):

    peaks, _ = find_peaks(inst_rho_full, distance=5, width=None, height=max(inst_rho_full)/2, prominence=max(inst_rho_full)*1/3)
    No_peaks = len(peaks)
                    
    if plotting == True:
        
        time.sleep(0.1) # for readablility, potentially remove

        plt.figure()
        plt.plot(x_full, inst_rho_full, 'bo')
        plt.xlabel('x [-]')
        plt.ylabel(r'$\rho$ [g/mL]')
        plt.title(label)
        plt.text(0.95, 0.95, f'N_peaks = {No_peaks}', verticalalignment='top', horizontalalignment='right',
         transform=plt.gca().transAxes, fontsize=12, color='black', fontweight='bold')
        plt.show()
        
    return No_peaks

def fitting_function(x, c_dil, c_dense, k, x_edge):
    return c_dil + (c_dense - c_dil)/(1 + np.exp(-k*(x - x_edge)))

def perform_fit(x, density_profile, plotting=False, label=' '):
    # Initial guesses
    c_dil_ini = density_profile[0]
    c_dense_ini = density_profile[-1]
    x_diff = x[1:-1]
    dfdx = (density_profile[2:] - density_profile[:-2])/(x[2:] - x [:-2])
    x_edge_ini = x_diff[np.argmax(dfdx)]
    k_ini = max(dfdx)/c_dense_ini*4
    
    # Fitting 
    popt, pcov = curve_fit(fitting_function, x, density_profile, p0=[c_dil_ini, c_dense_ini, k_ini, x_edge_ini],
                      bounds=([0,0,0,0], [3,max(density_profile) + 0.01,1e10,1]))
    
    c_dil = popt[0]
    c_dense = popt[1]
    k = popt[2]
    x_edge = popt[3]
    
    # testing
                    
    if plotting == True:
        y_ini = fitting_function(x, c_dil_ini, c_dense_ini, k_ini, x_edge_ini)
        x_pred = np.linspace(0,1,100)
        y_pred = fitting_function(x_pred, c_dil, c_dense, k, x_edge)
        plt.figure()
        plt.plot(x, density_profile, 'bo')
        plt.plot(x, y_ini, 'g--', linewidth=1)
        plt.plot(x_pred, y_pred, 'r--', linewidth=2)
        plt.xlabel('x [-]')
        plt.ylabel(r'$\rho$ [g/mL]')
        plt.title(label + f'  {c_dense:.3f} g/mL')
        plt.show()
        
    return c_dense

# %% Main code

PS_yes_no = np.zeros([np.size(all_folders)])
c_dense_mean = np.zeros([np.size(all_folders)])
c_dense_std = np.zeros([np.size(all_folders)])
gamma_mean = np.zeros([np.size(all_folders)])
gamma_std = np.zeros([np.size(all_folders)])
flag = np.zeros([np.size(all_folders)])  


for i_seq, path in enumerate(all_folders):
    
    flag_count = 0
    values_c = []
    values_gamma = []

    for version in range(1,n_ver+1):
        
        path_ver = path + f'V{version}/'

        try:
            
            u = mda.Universe(path_ver + 'production.tpr', path_ver + 'production.xtc') 
            
            #define atom groups
            pep_all = u.segments[0].atoms
            water_all = u.segments[1].atoms
            ions_all = u.segments[2:].atoms
                        
            dens_pep = []
            dens_water = []
            dens_ions = []
            time_frames = []
            
            accepted = 0
            total = 0
            for frame in tqdm(u.trajectory[::stride]):
                
                box = u.dimensions
                box_center = box[:3] / 2 
                
                def density_along_z(z_coord, masses, Lz=box[2], nbins=nbins, area=box[0]*box[1]):                              
                    mass_per_bin, edges = np.histogram(z_coord, bins=nbins, range=(0.0, Lz), weights=masses)
                    dz = Lz / nbins
                    rho = mass_per_bin / (area * dz)*1.66054  # Da/A^3 to g/mL                
                    centers = 0.5 * (edges[1:] + edges[:-1])
                    return rho, centers
                
                # get median z position -> shift & wrap to make slab whole
                pep_coord_raw = pep_all.positions
                median_z_coord = np.median(pep_coord_raw[:,2])
                
                u.atoms.translate(box_center - np.array([0, 0, median_z_coord]))
                u.atoms.wrap()
                
                # repeat now for slab COM --> leads to slab COM in box center
                pep_coord_t1 = pep_all.center_of_mass()
                u.atoms.translate(box_center - np.array([0, 0, pep_coord_t1[2]]))
                u.atoms.wrap()
                
                profile_pep, centers_pep = density_along_z(pep_all.positions[:,2], pep_all.masses)
                profile_w, centers_w = density_along_z(water_all.positions[:,2], water_all.masses)
                profile_ions, centers_ions = density_along_z(ions_all.positions[:,2], ions_all.masses)
                
                # Get density profiles (total_protein, total_peptide, protein_pos, protein_neg, protein_aro)
                if filter_frames:
                    No_droplets = count_peaks(centers_pep, profile_pep, plotting=False, label=None)
                else:
                    No_droplets = 1
                
                if No_droplets == 1:
                    dens_pep.append(density_along_z(pep_all.positions[:,2], pep_all.masses)[0])
                    dens_water.append(density_along_z(water_all.positions[:,2], water_all.masses)[0])
                    dens_ions.append(density_along_z(ions_all.positions[:,2], ions_all.masses)[0])
                    time_frames.append(u.trajectory.time)
                    accepted += 1
                total += 1
                
            # For convergence analysis            
            print(f'\nACCEPTED FRAMES: {accepted/total*100:.1f} %\n')
                
            dens_pep = np.array(dens_pep)
            dens_water = np.array(dens_water)
            dens_ions = np.array(dens_ions)
            time_frames = np.array(time_frames)
                
            # Analyze convergence density
            fig, ax = plt.subplots(figsize=(5, 4))
            pcm = ax.pcolormesh(time_frames/1e6, np.linspace(0,1,nbins), dens_pep.T, cmap='gist_rainbow')
            ax.vlines(Equilibration, 0, 1, color='k')
            ax.set_xlabel('Time [us]')
            ax.set_ylabel('z position')
            ax.set_title(f'SEQ {i_seq+1} V{version}: Peptide density')
            cbar = fig.colorbar(pcm, ax=ax)
            plt.tight_layout()
            plt.show()
            
            fig, ax = plt.subplots(figsize=(5, 4))
            pcm = ax.pcolormesh(time_frames/1e6, np.linspace(0,1,nbins), dens_water.T, cmap='nipy_spectral')
            ax.vlines(Equilibration, 0, 1, color='k')
            ax.set_xlabel('Time [us]')
            ax.set_ylabel('z position')
            ax.set_title(f'SEQ {i_seq+1} V{version}: Water density')
            cbar = fig.colorbar(pcm, ax=ax)
            plt.tight_layout()
            plt.show()
            
            fig, ax = plt.subplots(figsize=(5, 4))
            pcm = ax.pcolormesh(time_frames/1e6, np.linspace(0,1,nbins), dens_ions.T, cmap='gist_stern')
            ax.vlines(Equilibration, 0, 1, color='k')
            ax.set_xlabel('Time [us]')
            ax.set_ylabel('z position')
            ax.set_title(f'SEQ {i_seq+1} V{version}: Ion density')
            cbar = fig.colorbar(pcm, ax=ax)
            plt.tight_layout()
            plt.show()
                        
            mask_equil = time_frames > Equilibration*1e6 
            
            # calculate density
            dp_pep = ((np.array(dens_pep[mask_equil]).mean(axis=0) + np.array(dens_pep[mask_equil]).mean(axis=0)[::-1])/2)[:int(nbins/2)]
            c_dense = perform_fit(np.linspace(0,1,int(nbins/2)), dp_pep, plotting=True, label=f'SEQ {i_seq+1} V{version}')
            values_c.append(c_dense)
            
            # interfacial tension
            data_energy = np.loadtxt(path_ver + 'energy.xvg', comments=['@', '#'])
            
            data_en_equil = data_energy[data_energy[:,0] > Equilibration*1e6 ]
            box_z = data_en_equil[:,1]
            p_xx = data_en_equil[:,2]
            p_yy = data_en_equil[:,3]
            p_zz = data_en_equil[:,4]
            
            gamma_raw_mean = 0.5*np.mean(box_z*(p_zz - p_xx/2 - p_yy/2))
            gamma = gamma_raw_mean*0.1  #mN/m
            values_gamma.append(gamma)
            
            
        except:
            print(F'SIM ERROR AT seq{i_seq+1} {sequences[i_seq]} V{version} \n')
            flag_count += 1
            
    if flag_count > n_ver/2:
        flag[i_seq] = 1    
        
    else:

        c_dense_mean[i_seq] = np.mean(values_c)
        c_dense_std[i_seq] = np.std(values_c)
        
        gamma_mean[i_seq] = np.mean(values_gamma)
        gamma_std[i_seq] = np.std(values_gamma)
        
        print(f'c_den = {c_dense_mean[i_seq]:.2f} +- {c_dense_std[i_seq]:.2f} g/mL')
        print(f'gamma = {gamma_mean[i_seq]:.2f} +- {gamma_std[i_seq]:.2f} mN/m')     
     
    
        
# %% Print out data:
    
if write_csv == True:
    with open(filename_out, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=';')
        row = ['sim_name', 'SEQUENCE', 'c_dense (mean)', 'c_dense (std)', 'gamma (mean)',
               'gamma (std)', 'flag',
               ]
        writer.writerow(row)
        
        for i, seq in enumerate(sequences):
            row = [sim_names[i], seq, c_dense_mean[i], c_dense_std[i], gamma_mean[i], gamma_std[i], flag[i]
                   ]
            writer.writerow(row)
  
     

