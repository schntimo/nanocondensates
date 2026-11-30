
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
import csv
from scipy.signal import find_peaks
from scipy import stats

import time # for testing purposes

# %% Inputs

path_results = './It_A3_S1_phase_sep_sequences.csv' 
filename_out = 'It_A3_S1_phase_sep_sequences_resampled.csv' 

No_resamples = 10 


# %% Read file

data_list = []
# Open the CSV file
with open(path_results, 'r') as file:
    for line in file:
        line = line.strip()
        values = line.split(';')
        values = [value for value in values]
        data_list.append(values)

data_array = np.array(data_list[1:])

# %% Resampling

all_samples = []

for seq_data in data_array:
    if (float(seq_data[1]) > 0.5) & (float(seq_data[-1]) < 0.5):
        new_items = []
        for idx in range(No_resamples - 1):
            
            new_dense = -1
            new_gamma = -1 
            while (new_dense < 0) or (new_gamma < 0):
                new_dense = np.random.normal(loc=float(seq_data[2]), scale=float(seq_data[3]))
                new_gamma = np.random.normal(loc=float(seq_data[4]), scale=float(seq_data[5]))
    
            new_item = np.array([seq_data[0], 1, str(new_dense), seq_data[3], str(new_gamma), seq_data[5], 0])
            new_items.append(new_item)
            
        all_samples.append(seq_data)
        for new_it in new_items: all_samples.append(new_it)
    
# %% Write new file
    
with open(filename_out, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile, delimiter=';')
    row = ['SEQUENCE', 'PS_yes_no', 'c_dense (mean)', 'c_dense (std)', 'gamma (mean)',
           'gamma (std)', 'flag',
           ]
    writer.writerow(row)
    
    for sample in all_samples:
        row = sample
        writer.writerow(row)




