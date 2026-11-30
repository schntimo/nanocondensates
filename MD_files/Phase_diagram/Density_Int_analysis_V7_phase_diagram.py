
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
import csv
from scipy.signal import find_peaks
from scipy import stats
import re


import time # for testing purposes
from tqdm import tqdm

# %% Inputs

folder_path_list = ['example_setup']
subfolder = 'Pep_1'                 
filename_out = f'cdil_cden_{subfolder}.csv'
                    
n_ver = 3
all_folders_raw = []
for folder_path in folder_path_list:
    directory = Path(folder_path)
    for path in directory.iterdir():
        if path.is_dir():
            all_folders_raw.append(str(path) + '/')
ionic_strengths = [re.search(r"\\([^\\]+)mM", path).group(1) for path in all_folders_raw]
all_folders = [folder + subfolder + '/' for folder in all_folders_raw]
            
Equilibration = 0             # frames before density calc, 100 = 1e6 frames (not implemented)
  
max_flag_fraction = 0.5         # Maximum fraction of droplet splits, then considered as no PS

L_z = 890                       #angstrom
No_slabs_per_chunk = 50

plotting = True
plot_flags = False
printing = True
write_csv = True


# %% Functions

def read_data_densities(file_path_density):
    """
    extracts mean chunk densities from file (symmetry at center assumed)
    
    """

    chunks = np.zeros((1), dtype=None)
    chunk_data = np.zeros((No_slabs_per_chunk,2,int(1e6)), dtype=None)

    with open(file_path_density, 'r') as f:
        lines = f.readlines()
    count = 0
    for i, line in enumerate(lines):
        line_elements = line.split(" ")
        if line_elements[0].isnumeric():
            line_elements[0] = float(line_elements[0])
            chunks = np.concatenate((chunks, np.array([line_elements[0]])), axis=0)
        if line_elements[0] == '':
            line_elements[2] = float(line_elements[2])
            line_elements[5] = float(line_elements[5][0:-1])
            chunk_data[np.mod(count, No_slabs_per_chunk), :, int(np.floor(count/No_slabs_per_chunk))] = np.array([line_elements[2], line_elements[5]])
            count = count+1
    
    chunks = chunks[1:]
    nonzero_mask = np.any(chunk_data != 0, axis=(0, 1))
    chunk_data = chunk_data[:,1,nonzero_mask]
    
    chunk_data_symmetric = 0.5*(chunk_data[0:int(No_slabs_per_chunk/2), :] + np.flip(chunk_data[int(No_slabs_per_chunk/2):, :]))
    chunk_mean_dens_symmetric = chunk_data_symmetric.mean(axis=-1)
    
    
    return chunks, chunk_mean_dens_symmetric, chunk_data_symmetric, chunk_data

def read_data(file_path_pressure):
    data = np.loadtxt(file_path_pressure)
    time = data[:,0][::7]
    pxx = data[1:,1][::7]
    pyy = data[2:,1][::7]
    pzz = data[3:,1][::7]
    pxy = data[4:,1][::7]
    pxz = data[5:,1][::7]
    pyz = data[6:,1][::7]
    
    p = np.array([pxx, pyy, pzz, pxy, pxz, pyz])
    
    return time, p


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

def perform_fit(x, density_profile, plotting=False, label=' ', thresh_dilute=1e6):
    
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
    
    # c_dil = popt[0] # inaccurate
    c_dense = popt[1]
    k = popt[2]
    x_edge = popt[3]
    
    # region_dilute_flag = np.exp(-k*(x - x_edge)) > thresh_dilute
    # c_dil = np.mean(density_profile[region_dilute_flag])
    c_dil = np.mean(density_profile[:6])
    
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
        # plt.vlines(x[region_dilute_flag][-1], 0, c_dense, 'g')
        plt.title(label + f'  {c_dense:.3f} g/mL')
        plt.show()
        
    return c_dense, c_dil

def calculate_mean_interfacial_tension(p):
    return np.mean((L_z/2)*(p[2] - p[1]/2 - p[0]/2))

def check_PS_yes_no(inst_density_profile_full, no_windows = 20, p_value = 1e-10, plotting_PS_yes_no = False):  # check if mean of middle 6 points is sign. different from average
    rho_avg = np.mean(inst_density_profile_full, axis=(0,1))
    
    binned_middle_dens = []
    bins = np.floor(np.linspace(0, np.size(inst_density_profile_full, 1), no_windows+1))
    for idx in range(no_windows):
        binned_middle_dens.append(np.mean(inst_density_profile_full[22:28, int(bins[idx]):int(bins[idx+1])]))
        
    _, p_test = stats.ttest_1samp(binned_middle_dens, rho_avg, alternative='greater')
    PS_yes = p_test < p_value
        
    if plotting_PS_yes_no == True: 
        plt.hist(binned_middle_dens, bins=10, alpha=0.7, color='blue', edgecolor='black')
        plt.axvline(rho_avg, color='red', linestyle='dashed', linewidth=2)
        plt.xlabel('middle density [mg/mL]')
        plt.ylabel('Frequency')
        plt.title(f'PS: {PS_yes}, p_value: {p_test}')
        plt.show()
    
    return PS_yes, p_test
        

x = np.linspace(0, 1, num=int(No_slabs_per_chunk/2))
x_full = np.linspace(0, 1, num=No_slabs_per_chunk)

# %% Main code

PS_yes_no = np.zeros([np.size(all_folders)])
c_dense_mean = np.zeros([np.size(all_folders)])
c_dense_std = np.zeros([np.size(all_folders)])
c_dil_mean = np.zeros([np.size(all_folders)]) 
c_dil_std = np.zeros([np.size(all_folders)]) 
gamma_mean = np.zeros([np.size(all_folders)])
gamma_std = np.zeros([np.size(all_folders)])

flag = np.zeros([np.size(all_folders)])  

c_dense_stde = np.zeros([np.size(all_folders)])
c_dil_stde = np.zeros([np.size(all_folders)])
gamma_stde = np.zeros([np.size(all_folders)])

for i_seq, path in tqdm(enumerate(all_folders)):
    flag_count = 0
    values_PS_yes_no = []
    values_c = []
    values_c_dil = []
    values_gamma = []

    
    for version in range(1,n_ver+1):
        file_path_density = path + 'V' + str(version) + '/densities_chunked.dat'
        file_path_pressure = path + 'V' + str(version) + '/pressure_vector.dat'
        
        try:
            # read data
            frames, p = read_data(file_path_pressure)
            frames_density, chunk_mean_dens_symmetric, _, inst_density_profile_full = read_data_densities(file_path_density)
            
            # PS yes no
            PS_yes, p_test = check_PS_yes_no(inst_density_profile_full, plotting_PS_yes_no = False)   
            
            if PS_yes == True:
                values_PS_yes_no.append(1)
                
                # trimming & averaging
                elements_to_trim = len(frames) % 10 + 10
                inst_density_profile_full_bagged = inst_density_profile_full[:,:-elements_to_trim].reshape(No_slabs_per_chunk, -1,10).mean(axis=-1)
                p_bagged = p[:,:-elements_to_trim].reshape(6, -1,10).mean(axis=-1)
                
                
                # perform flagging
                flags_density = np.zeros(len(inst_density_profile_full_bagged.T))
                for idx, profile in enumerate(inst_density_profile_full_bagged.T):
                    No_droplets = count_peaks(x_full, profile, plotting=plot_flags)
                    
                    if No_droplets > 1:
                        flags_density[idx] = 1

                idx_unflagged = np.where(flags_density < 0.5)

                fraction_flagged = np.sum(flags_density)/len(flags_density)
                
                if fraction_flagged > max_flag_fraction:
                    print(f'\n NO PS - TOO MANY SPLITS:')
                    values_PS_yes_no[-1] = 0
                    
                    if plotting == True:
                        plt.figure()
                        plt.plot(x, chunk_mean_dens_symmetric, 'ko')
                        plt.xlabel('x [-]')
                        plt.ylabel(r'$\rho$ [g/mL]')
                        plt.title(f'TOO MANY SPLITS - SEQ:  {i_seq + 1}')
                        plt.show()
                else:
                    # get cleaned data
                    inst_density_profile_full_bagged_clean = inst_density_profile_full_bagged.T[idx_unflagged]
                    final_density_profile = 0.5*(inst_density_profile_full_bagged_clean[:, 0:int(No_slabs_per_chunk/2)] 
                                                 + np.flip(inst_density_profile_full_bagged_clean[:, int(No_slabs_per_chunk/2):])).mean(axis=0)

                    p_bagged_clean = p_bagged.T[idx_unflagged].T
                    
                    c_dense, c_dil = perform_fit(x, final_density_profile, plotting=plotting, label=f'SEQ {i_seq+1} V{version}, IS: {ionic_strengths[i_seq]}mM')
                    
                    gamma = calculate_mean_interfacial_tension(p_bagged_clean)
                    
                    values_c.append(c_dense)
                    values_c_dil.append(c_dil)
                    values_gamma.append(gamma)
                    
                    if printing == True:
                        print('\n')
                        print(f'SUMMARY SEQUENCE {i_seq+1} version {version} IS: {ionic_strengths[i_seq]}mM:')
                        print(f'fraction flagged = {fraction_flagged:.2f}')
                        print(f'c_dense = {c_dense:.3f} g/mL')
                        print(f'c_dilute = {c_dil:.3g} g/mL')
                        print(f'gamma = {gamma:.2f} A*atm')
                                  
                
            else:
                values_PS_yes_no.append(0)
                
                if plotting == True:
                    plt.figure()
                    plt.plot(x, chunk_mean_dens_symmetric, 'bo')
                    plt.xlabel('x [-]')
                    plt.ylabel(r'$\rho$ [g/mL]')
                    plt.title(f'NO PS - SEQ:  {i_seq + 1} IS: {ionic_strengths[i_seq]}mM:')
                    plt.show()
                
                print(f'\n NO PS: seq{i_seq+1}  V{version} IS: {ionic_strengths[i_seq]}mM:')
                
            
        except:
            print(F'SIM ERROR AT seq{i_seq+1} V{version} IS: {ionic_strengths[i_seq]}mM:')
            flag_count += 1
            
    if flag_count > n_ver/2:
        flag[i_seq] = 1    
    else:
        
       
        PS_yes_no_allv = bool(np.round(sum(values_PS_yes_no)/len(values_PS_yes_no)))
        PS_yes_no[i_seq] = PS_yes_no_allv
        if PS_yes_no_allv:
            c_dense_mean[i_seq] = np.mean(values_c)
            c_dense_std[i_seq] = np.std(values_c)
            
            c_dil_mean[i_seq] = np.mean(values_c_dil)
            c_dil_std[i_seq] = np.std(values_c_dil)
            
            gamma_mean[i_seq] = np.mean(values_gamma)
            gamma_std[i_seq] = np.std(values_gamma)
            
            c_dense_stde[i_seq] = np.std(values_c)/len(values_c)**0.5
            c_dil_stde[i_seq] = np.std(values_c_dil)/len(values_c_dil)**0.5
            gamma_stde[i_seq] = np.std(values_gamma)/len(values_gamma)**0.5


# # additional criterion for flags
# indices_gamma_flags = np.where(gamma_mean < 0 )[0]
# for index in indices_gamma_flags:
#     flag[index] = 1
    
        
# %% Print out data:
    
if write_csv == True:
    with open(filename_out, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=';')
        row = ['Ionic strenght', 'PS_yes_no', 'c_dense (mean)', 'c_dense (std)', 'c_dense (SEM)',
               'c_dil (mean)', 'c_dil (std)', 'c_dil (SEM)', 'flag',
               
               ]
        writer.writerow(row)
        
        for i, _ in enumerate(PS_yes_no):
            row = [ionic_strengths[i], PS_yes_no[i], c_dense_mean[i], c_dense_std[i], c_dense_stde[i], c_dil_mean[i], c_dil_std[i], c_dil_stde[i], flag[i]
                   ]
            writer.writerow(row)
        
# %% Plot summary plot

idx_plot = np.where(flag == False)

# Create the plot
plt.figure(figsize=(8, 6))
plt.errorbar(c_dense_mean[idx_plot], c_dil_mean[idx_plot], xerr=c_dense_stde[idx_plot], yerr=c_dil_stde[idx_plot], fmt='o', capsize=5, linestyle='None', markersize=10, ecolor='black', capthick=2, markerfacecolor='blue')
plt.xlabel('rho_dense [g/mL]')
plt.ylabel('gamma [atm*A]')
plt.title('means with standard error')
plt.xlim([0.2, max(c_dense_mean+0.05)])
# plt.ylim([])
plt.yscale('log')
plt.grid()
plt.show()





    
        
        
     



