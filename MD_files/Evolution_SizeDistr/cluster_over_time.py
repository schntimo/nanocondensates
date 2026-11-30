"""
-count number of clusters across simulation (max )

"""


import numpy as np
import matplotlib.pyplot as plt

import matplotlib

from sklearn.cluster import DBSCAN
from itertools import product

import MDAnalysis as mda
from MDAnalysis.analysis import pca, rms, align, distances

from tqdm import tqdm

import pickle

matplotlib.rcParams['font.serif'] = ['Times New Roman']
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman']
matplotlib.rcParams['font.size'] = 12  

# %% Inputs

path_struc = './replica_3_large/Pep_2/final-structure_raw.dat'
path_traj = './replica_3_large/Pep_2/pulltraj.lammpstrj'   

out_path = './n_clusters_pep2_rep3_large.npy'
out_path_size = './size_distr_pep2_rep3_large.pkl'
out_path_n13 = './n13_pep2_rep3_large.pkl'

clustering_cutoff_COM = 30   # COM distance cutoff for clustering (Angstrom)

range_frames = [0, 1000]     # python indexing

# %% Code

u = mda.Universe(path_struc, path_traj, topology_format="DATA", format="LAMMPSDUMP")
box_dim = u.dimensions[:3]
masses = u.residues[0].atoms.masses


def com_computation_periodic(coordinates, ref_index=0, box_dim=box_dim):
    reference = coordinates[0]
    min_dist_idx = np.argmin([(coordinates-reference-box_dim)**2, (coordinates-reference)**2, (coordinates-reference+box_dim)**2],
                          axis=0)
    new_coordinates = coordinates+box_dim*(min_dist_idx-1)
    
    com = np.sum(new_coordinates*np.expand_dims(masses, 1), axis=0)/np.sum(masses)
    return com

def distance_periodic(x,y):
    dxi2 = np.min([(x-y)**2, (x-y+box_dim)**2, (x-y-box_dim)**2], axis=0)
    return np.sum(dxi2)**0.5

N_clusters = []
size_distributions = []
n_13_all = []
for _ in tqdm(u.trajectory[range_frames[0]:range_frames[1]], total=range_frames[1]-range_frames[0]):
    COM_residues_l = []
    for residue in u.residues:
        coords = residue.atoms.positions
        COM = com_computation_periodic(coords)
        COM_residues_l.append(COM)
    COM_residues = np.array(COM_residues_l)
    
    clustering = DBSCAN(eps=clustering_cutoff_COM, min_samples=2, metric=distance_periodic, n_jobs=1)
    clustering.fit(COM_residues)
    labels = clustering.labels_
    n_clus = max(labels)+1
    
    #get size distribution (based on COM positions)
    Rg_clusters = []
    for c in range(n_clus):
        idx = np.where(labels == c)[0]     
        pts = COM_residues[idx]           
    
        N = len(idx)
    
        diff = pts[:, None, :] - pts[None, :, :]
        dx2 = np.minimum.reduce([
            diff**2,
            (diff + box_dim)**2,
            (diff - box_dim)**2
        ])
        D2 = dx2.sum(axis=-1)    
    
        Rg2 = D2.sum() / (2 * N * N)
        Rg = np.sqrt(Rg2)
    
        Rg_clusters.append(Rg)
        
           
    mask = labels != -1
    filtered_labels = labels[mask]
    N_clus = np.bincount(filtered_labels)
    N_13 = N_clus**(1/3)
        
    
    Rg_cluster = np.array(Rg_clusters)
    
    frame = u.trajectory.frame
    N_clusters.append([frame, n_clus])
    size_distributions.append([frame, Rg_clusters])
    n_13_all.append([frame, N_13])
    
    print(f'Frame {frame}: N_clusters ) {n_clus}')
    
N_clusters_np = np.array(N_clusters)
np.save(out_path, N_clusters_np)

with open(out_path_size, "wb") as f:
    pickle.dump(size_distributions, f)

with open(out_path_n13, "wb") as f:
    pickle.dump(n_13_all, f)


  
    
    



