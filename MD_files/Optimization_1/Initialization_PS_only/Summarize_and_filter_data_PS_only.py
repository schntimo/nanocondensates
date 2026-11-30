"""
Summarizes simulation data and generate csv file

If there are outliers or if equal or more than 50% of the simulations have failed, the data is flagged

"""

import numpy as np
import matplotlib.pyplot as plt
import csv


# %% Inputs

path_sim_files = './Simulation_files_PS_only'
path_sequences = './Initial_sequences_PS_only.txt'
file_name_out = './Initial_sequences_PS_only_results.csv'

all_folders = []
for i in range(1,500+1):
    full_path = path_sim_files + 'Ini_' + str(i) + '\\'
    all_folders.append(full_path)
    
No_slabs_per_chunk = 50
Equilibration_frames = 0

show_plots = True
write_csv = False


# %% Read sequences

# Read sequences
sequences = []
sim_names = []
with open(path_sequences, 'r') as file:
    for line in file:
        parts = line.strip().split(': ')
        sequences.append(parts[1])
        sim_names.append(parts[0])

n_sims = len(sequences)

     
# %% Read densities

def read_data_densities(file_path_density):
    """
    extracts mean chunk densities from file (symmetry at center assumed)
    
    """
    flag = False
    try:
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
    
    except:
        print(" \n Data read error \n")
        flag = True   
        chunks = []
        chunk_data_symmetric = []
    
    return chunks, chunk_data_symmetric, flag


PS_yes_no = np.zeros(n_sims)
PS_flag = np.zeros(n_sims)

for i_seq, path in enumerate(all_folders):
    print(f"Reading file {i_seq}")
    file_path_density = path + 'densities_chunked.dat'
    chunks, chunk_data_symmetric, flag = read_data_densities(file_path_density)
    chunk_mean_dens_symmetric = np.array(chunk_data_symmetric).T[Equilibration_frames:].mean(axis=0)
    
    factor_dense_dilute = chunk_mean_dens_symmetric[-1]/chunk_mean_dens_symmetric[0]
    
    if show_plots == True:
        plt.figure(figsize=(10, 6))
        plt.plot(np.linspace(0,1,len(chunk_mean_dens_symmetric)),chunk_mean_dens_symmetric, marker='.', linestyle='-', color='k')
        plt.xlabel('Distance [-]')
        plt.ylabel('Density [g/mL]')
        plt.title(f'{i_seq+1}: {sequences[i_seq]}')
        plt.grid(True)
        plt.show()
        
    if factor_dense_dilute > 3:
        PS_yes_no[i_seq] = 1
    
    if flag == True:
        PS_flag[i_seq] = 1
        
        
    
    
# %% Write csv

if write_csv == True:
    
    with open(file_name_out, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=';')
        row = ['SEQUENCE', 'PS_yes_no', 'flag']
        writer.writerow(row)
        for i, seq in enumerate(sequences):
            row = [seq, PS_yes_no[i], PS_flag[i]]
            writer.writerow(row)
            
 
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
