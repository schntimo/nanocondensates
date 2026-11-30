"""
-count number of clusters across simulation (max )

"""


# import mdtraj as md
import numpy as np
import matplotlib.pyplot as plt

import matplotlib
from matplotlib.ticker import NullLocator, NullFormatter

from sklearn.cluster import DBSCAN
from itertools import product

import MDAnalysis as mda
from MDAnalysis.analysis import pca, rms, align, distances
import matplotlib.ticker as mticker  

from tqdm import tqdm

import pickle


matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Verdana']
matplotlib.rcParams['font.size'] = 12  # Adjust the size as needed

# %% Inputs

all_n_clusters_pep1 = ['./n_clusters_pep1_rep1.npy',
                       './n_clusters_pep1_rep2.npy',
                       './n_clusters_pep1_rep3.npy',
                       './n_clusters_pep1_rep4.npy',
                       './n_clusters_pep1_rep5.npy',
                       ]
all_n_clusters_pep2 = ['./n_clusters_pep2_rep1.npy',
                       './n_clusters_pep2_rep2.npy',
                       './n_clusters_pep2_rep3.npy',
                       './n_clusters_pep2_rep4.npy',
                       './n_clusters_pep2_rep5.npy',
                       ]

all_sd_pep1 =         ['./size_distr_pep1_rep1.pkl',
                       './size_distr_pep1_rep2.pkl',
                       './size_distr_pep1_rep3.pkl',
                       './size_distr_pep1_rep4.pkl',
                       './size_distr_pep1_rep5.pkl',
                       ]
all_sd_pep2 =         ['./size_distr_pep2_rep1.pkl',
                       './size_distr_pep2_rep2.pkl',
                       './size_distr_pep2_rep3.pkl',
                       './size_distr_pep2_rep4.pkl',
                       './size_distr_pep2_rep5.pkl',
                       ] 

all_n13_pep1 =        ['./n13_pep1_rep1.pkl',
                       './n13_pep1_rep2.pkl',
                       './n13_pep1_rep3.pkl',
                       './n13_pep1_rep4.pkl',
                       './n13_pep1_rep5.pkl',
                       ] 
all_n13_pep2 =        ['./n13_pep2_rep1.pkl',
                       './n13_pep2_rep2.pkl',
                       './n13_pep2_rep3.pkl',
                       './n13_pep2_rep4.pkl',
                       './n13_pep2_rep5.pkl',
                       ] 


all_n_clusters_pep1_large = ['./n_clusters_pep1_rep1_large.npy',
                       './n_clusters_pep1_rep2_large.npy',
                       './n_clusters_pep1_rep3_large.npy',
                       ]
all_n_clusters_pep2_large = ['./n_clusters_pep2_rep1_large.npy',
                       './n_clusters_pep2_rep2_large.npy',
                       './n_clusters_pep2_rep3_large.npy',
                       ]

all_sd_pep1_large =   ['./size_distr_pep1_rep1_large.pkl',
                       './size_distr_pep1_rep2_large.pkl',
                       './size_distr_pep1_rep3_large.pkl',
                       ]
all_sd_pep2_large =   ['./size_distr_pep2_rep1_large.pkl',
                       './size_distr_pep2_rep2_large.pkl',
                       './size_distr_pep2_rep3_large.pkl',
                       ] 

all_n13_pep1_large =  ['./n13_pep1_rep1_large.pkl',
                       './n13_pep1_rep2_large.pkl',
                       './n13_pep1_rep3_large.pkl',
                       ] 
all_n13_pep2_large =  ['./n13_pep2_rep1_large.pkl',
                       './n13_pep2_rep2_large.pkl',
                       './n13_pep2_rep3_large.pkl',
                       ] 


# %% Defintions

w_size = 10

def smooth_monot(n_clus, w_size=w_size):
    
    new_n_clus = np.copy(n_clus)
    for idx, _ in enumerate(n_clus[w_size:-w_size], start=w_size):
        
        majority_vote = np.bincount(n_clus[idx-w_size:idx+w_size+1]).argmax()
        
        if (majority_vote in n_clus[idx-w_size:idx]) and (majority_vote in n_clus[idx+1:idx+w_size+1]):
            new_n_clus[idx] = majority_vote
    
    return new_n_clus


# %% Process data standard size

all_rg_means_1 = []
all_rg_means_2 = []
all_n13_means_1 = []
all_n13_means_2 = []
all_n_clus_1_sm = []
all_n_clus_2_sm = []

for path_n_clus_pep1, path_n_clus_pep2, path_sd_pep1, path_sd_pep2, path_n13_pep1, path_n13_pep2 in zip(all_n_clusters_pep1, all_n_clusters_pep2, all_sd_pep1, all_sd_pep2, all_n13_pep1, all_n13_pep2):
    
    data_1 = np.load(path_n_clus_pep1)
    data_2 = np.load(path_n_clus_pep2)
    
    load = lambda f: pickle.load(open(f, 'rb'))
    
    data_sd_1  = load(path_sd_pep1)
    data_sd_2  = load(path_sd_pep2)
    data_n13_1 = load(path_n13_pep1)
    data_n13_2 = load(path_n13_pep2)
    
    times_1 = data_1[:,0]
    n_clus_1 = data_1[:,1]
    times_2 = data_2[:,0]
    n_clus_2 = data_2[:,1]
    
    # Add filter -- majority vote of adjacent points, if they exist left and right of point
    n_clus_1_sm = smooth_monot(n_clus_1)
    n_clus_2_sm = smooth_monot(n_clus_2)   
    
    # Process lists
    rg_means_1 = []
    n13_means_1 = []
    for idx, distr in enumerate(data_sd_1):
        rg_mean = np.mean(distr[1])
        n13_mean = np.mean(data_n13_1[idx][1])
        
        rg_means_1.append(rg_mean)
        n13_means_1.append(n13_mean)   
        
    rg_means_2 = []
    n13_means_2 = []
    for idx, distr in enumerate(data_sd_2):
        rg_mean = np.mean(distr[1])
        n13_mean = np.mean(data_n13_2[idx][1])
        
        rg_means_2.append(rg_mean)
        n13_means_2.append(n13_mean)   
        
    all_rg_means_1.append(rg_means_1)
    all_rg_means_2.append(rg_means_2)
    
    all_n13_means_1.append(n13_means_1)
    all_n13_means_2.append(n13_means_2)
    
    all_n_clus_1_sm.append(n_clus_1_sm)
    all_n_clus_2_sm.append(n_clus_2_sm)
    

all_rg_means_1 = np.array(all_rg_means_1)
all_rg_means_2 = np.array(all_rg_means_2)
all_n13_means_1 = np.array(all_n13_means_1)
all_n13_means_2 = np.array(all_n13_means_2)
all_n_clus_1_sm = np.array(all_n_clus_1_sm)
all_n_clus_2_sm = np.array(all_n_clus_2_sm)

all_rg_means_1_mean = np.mean(all_rg_means_1, axis=0)
all_rg_means_1_sd = np.std(all_rg_means_1, axis=0)
all_rg_means_2_mean = np.mean(all_rg_means_2, axis=0)
all_rg_means_2_sd = np.std(all_rg_means_2, axis=0)

all_n13_means_1_mean = np.mean(all_n13_means_1, axis=0)
all_n13_means_1_sd = np.std(all_n13_means_1, axis=0)
all_n13_means_2_mean = np.mean(all_n13_means_2, axis=0)
all_n13_means_2_sd = np.std(all_n13_means_2, axis=0)

all_n_clus_1_sm_mean = np.mean(all_n_clus_1_sm, axis=0)
all_n_clus_1_sm_sd = np.std(all_n_clus_1_sm, axis=0)
all_n_clus_2_sm_mean = np.mean(all_n_clus_2_sm, axis=0)
all_n_clus_2_sm_sd = np.std(all_n_clus_2_sm, axis=0)


# %% Process data large size

all_rg_means_1_large = []
all_rg_means_2_large = []
all_n13_means_1_large = []
all_n13_means_2_large = []
all_n_clus_1_sm_large = []
all_n_clus_2_sm_large = []

for path_n_clus_pep1, path_n_clus_pep2, path_sd_pep1, path_sd_pep2, path_n13_pep1, path_n13_pep2 in zip(all_n_clusters_pep1_large, all_n_clusters_pep2_large, all_sd_pep1_large, all_sd_pep2_large, all_n13_pep1_large, all_n13_pep2_large):
    
    data_1 = np.load(path_n_clus_pep1)
    data_2 = np.load(path_n_clus_pep2)
    
    load = lambda f: pickle.load(open(f, 'rb'))
    
    data_sd_1  = load(path_sd_pep1)
    data_sd_2  = load(path_sd_pep2)
    data_n13_1 = load(path_n13_pep1)
    data_n13_2 = load(path_n13_pep2)
    
    times_1_large = data_1[:,0]
    n_clus_1 = data_1[:,1]
    times_2_large = data_2[:,0]
    n_clus_2 = data_2[:,1]
    
    # Add filter -- majority vote of adjacent points, if they exist left and right of point
    n_clus_1_sm = smooth_monot(n_clus_1)
    n_clus_2_sm = smooth_monot(n_clus_2)   
    
    # Process lists
    rg_means_1 = []
    n13_means_1 = []
    for idx, distr in enumerate(data_sd_1):
        rg_mean = np.mean(distr[1])
        n13_mean = np.mean(data_n13_1[idx][1])
        
        rg_means_1.append(rg_mean)
        n13_means_1.append(n13_mean)   
        
    rg_means_2 = []
    n13_means_2 = []
    for idx, distr in enumerate(data_sd_2):
        rg_mean = np.mean(distr[1])
        n13_mean = np.mean(data_n13_2[idx][1])
        
        rg_means_2.append(rg_mean)
        n13_means_2.append(n13_mean)   
        
    all_rg_means_1_large.append(rg_means_1)
    all_rg_means_2_large.append(rg_means_2)
    
    all_n13_means_1_large.append(n13_means_1)
    all_n13_means_2_large.append(n13_means_2)
    
    all_n_clus_1_sm_large.append(n_clus_1_sm)
    all_n_clus_2_sm_large.append(n_clus_2_sm)
    

all_rg_means_1_large = np.array(all_rg_means_1_large)
all_rg_means_2_large = np.array(all_rg_means_2_large)
all_n13_means_1_large = np.array(all_n13_means_1_large)
all_n13_means_2_large = np.array(all_n13_means_2_large)
all_n_clus_1_sm_large = np.array(all_n_clus_1_sm_large)
all_n_clus_2_sm_large = np.array(all_n_clus_2_sm_large)

all_rg_means_1_mean_large = np.mean(all_rg_means_1_large, axis=0)
all_rg_means_1_sd_large = np.std(all_rg_means_1_large, axis=0)
all_rg_means_2_mean_large = np.mean(all_rg_means_2_large, axis=0)
all_rg_means_2_sd_large = np.std(all_rg_means_2_large, axis=0)

all_n13_means_1_mean_large = np.mean(all_n13_means_1_large, axis=0)
all_n13_means_1_sd_large = np.std(all_n13_means_1_large, axis=0)
all_n13_means_2_mean_large = np.mean(all_n13_means_2_large, axis=0)
all_n13_means_2_sd_large = np.std(all_n13_means_2_large, axis=0)

all_n_clus_1_sm_mean_large = np.mean(all_n_clus_1_sm_large, axis=0)
all_n_clus_1_sm_sd_large = np.std(all_n_clus_1_sm_large, axis=0)
all_n_clus_2_sm_mean_large = np.mean(all_n_clus_2_sm_large, axis=0)
all_n_clus_2_sm_sd_large = np.std(all_n_clus_2_sm_large, axis=0)
        


# %% Plotting standard size

# Plot 1
plt.figure(figsize=(5.0,2.5))
plt.plot(times_1/2, all_n_clus_1_sm_mean, '-', color='m', label=r'Peptide 1')
plt.plot(times_2/2, all_n_clus_2_sm_mean, '-', color='k', label=r'Peptide 2')

lower_1 = np.maximum(all_n_clus_1_sm_mean - all_n_clus_1_sm_sd, 1e-6)
upper_1 = all_n_clus_1_sm_mean + all_n_clus_1_sm_sd

lower_2 = np.maximum(all_n_clus_2_sm_mean - all_n_clus_2_sm_sd, 1e-6)
upper_2 = all_n_clus_2_sm_mean + all_n_clus_2_sm_sd

plt.fill_between(
    times_1 / 2, lower_1, upper_1,
    color='m', alpha=0.2, linewidth=0
)

plt.fill_between(
    times_2 / 2, lower_2, upper_2,
    color='k', alpha=0.2, linewidth=0
)

plt.legend(frameon=False)
plt.ylabel('Number of clusters')
plt.xlabel('Simulation time [ns]')
plt.yscale('log')
plt.gca().yaxis.set_major_formatter(         
        mticker.FuncFormatter(lambda y, _: f'{y:g}'))

plt.tight_layout()
plt.savefig('cluster_evol_replicas.png',dpi=400, transparent=True)
plt.show()



# Plot 2
markersize = 6

x_fit = np.linspace(1.8, 60, 100)
y_fit = x_fit**(1/3) * 3.3

fig, ax = plt.subplots(figsize=(5.0, 2.5))

# Convert to arrays
x1 = np.array(times_1) / 2
y1 = np.array(all_n13_means_1_mean)
sd1 = np.array(all_n13_means_1_sd)

x2 = np.array(times_2) / 2
y2 = np.array(all_n13_means_2_mean)  
sd2 = np.array(all_n13_means_2_sd)

# Shaded SD regions
lower1 = np.maximum(y1 - sd1, 1e-6)
upper1 = y1 + sd1

lower2 = np.maximum(y2 - sd2, 1e-6)
upper2 = y2 + sd2

ax.fill_between(x1, lower1, upper1, color='m', alpha=0.2, linewidth=0)
ax.fill_between(x2, lower2, upper2, color='k', alpha=0.2, linewidth=0)

# Mean points
ax.plot(x1, y1, 'o', color='m', label=r'Peptide 1', markersize=markersize)
ax.plot(x2, y2, 'o', color='k', label=r'Peptide 2', markersize=markersize)

# Fit line
ax.plot(x_fit, y_fit, 'k--', linewidth=1.3)

ax.legend(frameon=False, loc='lower right')
ax.set_ylabel(r'$\langle N_{\mathrm{m}}^{1/3} \rangle \propto \langle d \rangle $')
ax.set_xlabel('Simulation time [ns]')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_ylim(1.5, 15)

ax.set_yticks([10])   # optional, keep if you want a specific tick

# Remove all other labels
ax.yaxis.set_major_formatter(NullFormatter())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_yticklabels(['10'])  # optional

fig.tight_layout()
fig.savefig('cluster_evol3_replicas.png', dpi=400, transparent=True)
plt.show()


# %% Comparison to different box sizes

# Plot 2
markersize = 6


fig, ax = plt.subplots(figsize=(5.0, 3.5))

# Convert to arrays
x1 = np.array(times_1) / 2
y1 = np.array(all_n13_means_1_mean)
sd1 = np.array(all_n13_means_1_sd)

x2 = np.array(times_1_large) / 2
y2 = np.array(all_n13_means_1_mean_large)  
sd2 = np.array(all_n13_means_1_sd_large)

x3 = np.array(times_2) / 2
y3 = np.array(all_n13_means_2_mean)
sd3 = np.array(all_n13_means_2_sd)

x4 = np.array(times_2_large) / 2
y4 = np.array(all_n13_means_2_mean_large)  
sd4 = np.array(all_n13_means_2_sd_large)

# Shaded SD regions
lower1 = np.maximum(y1 - sd1, 1e-6)
upper1 = y1 + sd1

lower2 = np.maximum(y2 - sd2, 1e-6)
upper2 = y2 + sd2

lower3 = np.maximum(y3 - sd3, 1e-6)
upper3 = y3 + sd3

lower4 = np.maximum(y4 - sd4, 1e-6)
upper4 = y4 + sd4

ax.fill_between(x1, lower1, upper1, color='m', alpha=0.2, linewidth=0)
ax.fill_between(x2, lower2, upper2, color='r', alpha=0.2, linewidth=0)
ax.fill_between(x3, lower3, upper3, color='k', alpha=0.2, linewidth=0)
ax.fill_between(x4, lower4, upper4, color='grey', alpha=0.2, linewidth=0)

# Mean points
ax.plot(x1, y1, '.', color='m', label=r'Peptide 1 (Original box)', markersize=markersize)
# ax.plot(x2, y2, 'o', color='w', label=r'Large box', markersize=markersize, markeredgecolor="r")
ax.plot(x2, y2, '1', color='r', label=r'Peptide 1 (Large box)', markersize=markersize)
ax.plot(x3, y3, '.', color='k', label=r'Peptide 2 (Original box)', markersize=markersize)
ax.plot(x4, y4, '1', color='grey', label=r'Peptide 2 (Large box)', markersize=markersize)

# Fit line

ax.legend(frameon=False, loc='upper left', fontsize=10)
ax.set_ylabel(r'$\langle N_{\mathrm{m}}^{1/3} \rangle \propto \langle d \rangle $')
ax.set_xlabel('Simulation time [ns]')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_ylim(2, 15)
# ax.set_xlim([0.1, 500])
ax.set_yticks([10])   # optional, keep if you want a specific tick
# ax.set_title('Peptide 1')

# Remove all other labels
ax.yaxis.set_major_formatter(NullFormatter())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_yticklabels(['10'])  # optional

fig.tight_layout()
fig.savefig('compare_pep_sizes.png', dpi=400, transparent=True)
plt.show()





