import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib
from scipy.integrate import trapezoid
import os

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Verdana']
matplotlib.rcParams['font.size'] = 12  # Adjust the size as needed


# %% Inputs

path_data = './Results.xlsx'


# %% Code

df_LG_homo = pd.read_excel(path_data, sheet_name='LowG_homo')
df_HG_homo = pd.read_excel(path_data, sheet_name='HiG_homo')
df_LG_hete = pd.read_excel(path_data, sheet_name='LowG_hetero')

x_LG_hom = df_LG_homo.iloc[0:7, 0]
V_LG_hom = df_LG_homo.iloc[0:7, 4]
V_SE_LG_hom = df_LG_homo.iloc[0:7, 5]

x_HG_hom = df_HG_homo.iloc[0:7, 0]
V_HG_hom = df_HG_homo.iloc[0:7, 4]
V_SE_HG_hom = df_HG_homo.iloc[0:7, 5]

plt.figure(figsize=(4.5,2.5))
plt.errorbar(x_LG_hom, V_LG_hom, yerr=V_SE_LG_hom, label='Peptide 1', marker='o', markeredgecolor='k', color='m', ecolor='k', elinewidth=1, capsize=2)
plt.errorbar(x_HG_hom, V_HG_hom, yerr=V_SE_HG_hom, label='Peptide 2', marker='o', markeredgecolor='k', color='k', ecolor='k', elinewidth=1, capsize=2)
plt.xlabel(r'$N_{\text{pep}}$')
plt.xscale('log')
plt.ylabel(r'PMF$_{\text{max}}$  [kcal/mol]')
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig('barrier_1.png', dpi=400, transparent=True)
plt.show()


x_HG_het = df_LG_hete.iloc[0:7, 1]
V_HG_het = df_LG_hete.iloc[0:7, 4]
V_SE_HG_het = df_LG_hete.iloc[0:7, 5]

plt.figure(figsize=(4.5,2.5))
plt.errorbar(x_HG_het, V_HG_het, yerr=V_SE_HG_het, label='Peptide 1', marker='o', markeredgecolor='k', color='m', ecolor='k', elinewidth=1, capsize=2)
plt.xlabel(r'$N_{\text{pep,c}_2}$')
plt.xscale('log')
plt.ylabel(r'PMF$_{\text{max}}$  [kcal/mol]')
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig('barrier_2.png', dpi=400, transparent=True)
plt.show()



